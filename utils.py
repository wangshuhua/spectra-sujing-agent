"""通用工具：ID / sha256 / MinIO key 规则 / 归一化 / 耗时装饰器 / RRF。"""
from __future__ import annotations

import hashlib
import logging
import time
import traceback
import uuid
from typing import Any, Dict, Iterable, List, Sequence, Tuple

from fastapi.responses import JSONResponse

logger = logging.getLogger(__name__)


def return_error(error_message: str) -> JSONResponse:
    return JSONResponse({"success": False, "type": "error", "error": error_message})


def generate_id(prefix: str = "") -> str:
    try:
        raw = str(uuid.uuid4())
        return f"{prefix}{raw}" if prefix else raw
    except Exception:  # pragma: no cover
        logger.error("Error generating ID:\n%s", traceback.format_exc())
        return None


def new_run_id() -> str:
    """一次端到端跑的标识，进 agent_trace / 图谱溯源字段（kg_run_id）。"""
    return generate_id("run_")


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def object_key(digest: str, filename: str = "") -> str:
    """MinIO key 规则（§5.1）：sha256 前 2 位分片 + 内容哈希 → 幂等去重。

    例：`a3/a3f9...c1/原图_0001.jpg`
    """
    shard = digest[:2]
    tail = filename or "blob"
    return f"{shard}/{digest}/{tail}"


def element_object_key(batch_id: str, element_id: str, kind: str) -> str:
    """元素产物 key（§5.1）：{batch_id}/{element_id}/rgba.png|mask.png"""
    return f"{batch_id}/{element_id}/{kind}"


def asset_pixels(asset_id: str) -> str:
    """原图（L1 入册的那张图）→ 模型/渲染可读的本地路径；拿不到返回 ""（不抛）。

    给 L2 像素合成用：切元素图层必须拿**真实原图像素**当底色，
    否则（stub 时代）元素子图是纯色填充 → 真双塔下所有元素向量塌成同一点，
    相似度全 1.0（本轮在 153 真双塔上暴露）。
    """
    from config import MINIO_BUCKET_ORIGINALS
    from core.storage import minio_gateway
    from database import NoFilterSession
    from model import Asset

    s = NoFilterSession()
    try:
        asset = s.get(Asset, asset_id) if asset_id else None
        key = asset.object_key if asset else ""
    finally:
        s.close()
    if not key:
        return ""
    try:
        return minio_gateway().local_path(MINIO_BUCKET_ORIGINALS, str(key)) or ""
    except Exception as exc:      # noqa: BLE001  原图不可达 → 让调用方退回原行为
        logger.warning("原图像素不可达 asset=%s：%s", asset_id, exc)
        return ""


def resolve_element_pixels(rgba_key: str) -> str:
    """元素 RGBA 子图 → **模型服务可读的本地路径**；拿不到就抛，绝不回 key 让下游猜。

    为什么单独一个函数：embed 入库侧原来写的是
        `store.local_path(...) or (layer.rgba_key or layer.element_id)`
    这个 `or` 兜底把**对象存储 key 当成了文件路径**传下去。mock 模式下 key 恰好
    是 mock_root 下的相对路径，所以本地冒烟"看起来能跑"；一旦落到真容器里
    （工作目录 ≠ mock_root）就变成 "拿不到图片文件：b_xxx/e_yyy/rgba.png"。
    更糟的是它**只在检索侧炸**，入库已经写成功了 —— 于是账上有元素、库里有向量，
    但证据 0 条，现场看起来像"检索召回不了"，其实是根本没读到像素。

    真 MinIO 模式下 local_path() 会先下载到临时文件（同样返回可读路径）。
    """
    if not rgba_key:
        raise FileNotFoundError("元素没有像素产物（rgba_key 为空），无法送模型")
    from config import MINIO_BUCKET_ELEMENTS
    from core.storage import minio_gateway

    local = minio_gateway().local_path(MINIO_BUCKET_ELEMENTS, str(rgba_key))
    if not local:
        raise FileNotFoundError(
            f"像素账里没有这个对象：{MINIO_BUCKET_ELEMENTS}/{rgba_key}"
            "（对象存储不可达或产物未落盘；宁可显式失败，不把 key 当路径递给模型服务）")
    return local


def element_crop_bbox(rgba_key: str, fallback_bbox: tuple) -> tuple:
    """元素 RGBA 子图的送检 bbox：子图本身就是元素 → 取满幅。

    ★ 为什么不能直接把原图 bbox 递给 embed 服务：
      L2 落盘的 `{batch}/{element}/rgba.png` 尺寸是 **bbox 裁切后**的 w×h
      （见 StubSAM2.render_rgba_png / 真实 SAM2 同口径），而 `layer.bbox` 是
      **原图坐标系**。把后者递到子图上裁剪，会裁到图像外：
        x=W → w 变成负数 → 服务报 "bbox 裁出的区域过小" HTTP 400
      现象是"分解出了 12 个元素，但入库/检索 0 个"，极易被误判成模型召回差。
      （本轮在 153 真双塔上首次暴露：5 张海报 60 元素全部入库失败。）

    读不到像素（真 MinIO 挂了一次 / 产物缺失）时退回原图 bbox，
    由调用方决定是否失败 —— 这里不静默返回 (0,0,0,0)。
    """
    from PIL import Image

    if rgba_key:
        try:
            from core.storage import minio_gateway
            from config import MINIO_BUCKET_ELEMENTS

            local = minio_gateway().local_path(MINIO_BUCKET_ELEMENTS, str(rgba_key))
            if local:
                with Image.open(local) as im:
                    w, h = im.size
                if w >= 8 and h >= 8:
                    return (0, 0, w, h)
        except Exception:      # noqa: BLE001  探测失败不算致命，退回原图口径
            pass
    return tuple(fallback_bbox)


def l2_normalize(vec: Sequence[float]) -> List[float]:
    import numpy as np

    arr = np.asarray(vec, dtype="float32")
    norm = float(np.linalg.norm(arr))
    if norm == 0.0:
        return arr.tolist()
    return (arr / norm).tolist()


def normalization(query_results: Dict[str, Any]) -> List[float]:
    """Milvus L2 距离 → [0,1] 相似度（沿用参考工程口径）。

    注意：本项目向量度量锁 COSINE（§5.2），COSINE 下 distance 本身就是相似度，
    不要过这个函数——保留它只为兼容历史 L2 集合。
    """
    distances = query_results["distances"][0]
    return [1 - (d / 2) for d in distances]


def rrf_fuse(rankings: Sequence[Sequence[str]], k: int = 60) -> List[Tuple[str, float]]:
    """Reciprocal Rank Fusion（§6：词账与向量账/双塔召回的融合，k=60）。

    rankings: 每一路的有序 id 列表（第 1 名 index=0 → rank=1）。
    返回按融合分降序的 (id, score)。
    """
    scores: Dict[str, float] = {}
    for one_rank in rankings:
        for rank, item_id in enumerate(one_rank, start=1):
            scores[item_id] = scores.get(item_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda kv: kv[1], reverse=True)


def calculate_runtime(func):
    def wrapper(*args, **kwargs):
        start = time.time()
        result = func(*args, **kwargs)
        logger.info("函数 %s 运行时间: %.6f 秒", func.__name__, time.time() - start)
        return result

    return wrapper


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def safe_json(obj: Any) -> str:
    import json

    try:
        return json.dumps(obj, ensure_ascii=False, default=str)
    except Exception:
        return "{}"


def dedupe_keep_order(items: Iterable[str]) -> List[str]:
    seen = set()
    out: List[str] = []
    for it in items:
        if it not in seen:
            seen.add(it)
            out.append(it)
    return out


def static_index_response(subdir: str = "static", filename: str = "index.html"):
    """返回工程 static/<filename>（演示 UI 首页）。

    为什么不用 Jinja2：这一页没有服务端模板变量 —— 全部数据由前端打 /ui/* 取。
    少一个渲染层，静态页就能被 nginx 直接接管，后端只当数据口。
    文件缺失时回**明确失败**而不是空 200：那种"页面打开了但是空白"最难排查。
    """
    from config import BASE_DIR
    from fastapi.responses import FileResponse, JSONResponse

    target = (BASE_DIR / subdir / filename).resolve()
    try:
        target.relative_to((BASE_DIR / subdir).resolve())     # 防 ../ 越界
    except ValueError:
        return JSONResponse(status_code=400,
                            content={"isSuccess": False, "data": None,
                                     "errorMessage": "非法的静态文件路径"})
    if not target.is_file():
        return JSONResponse(status_code=404,
                            content={"isSuccess": False, "data": None,
                                     "errorMessage": f"静态页面缺失：{target}"})
    return FileResponse(target, media_type="text/html; charset=utf-8")
