"""特征抽取 → Milvus upsert（§8 第 3 步 / §5.2）。

三个表征同时写入（谁负责召回、谁负责精度，见 §3.2）：
  sj_dino_element  DINOv2 1024d  召回主力（抗裁剪/调色/遮挡）
  sj_clip_element  Chinese-CLIP 1024d  召回补集（文搜图、仿冒字标、矢量重绘）
  sj_logo_reg      商标自注册库（种子池主线 —— R1：外部反查接口不可用）

幂等键 = `sha256 + model_ver`（§5.5）：同一元素重复入库只覆盖不增行，
失败只重跑该元素，这是"改判即时回流"的前提。
★ 换 embedding 模型必须全量重刷向量库 → 写 model_ver 表才能做 A/B 与灰度回滚。
"""
from __future__ import annotations

from pathlib import Path

import logging
import time
from typing import Dict, List

from sqlalchemy import select

from config import (
    COLL_CLIP,
    COLL_DINO,
    COLL_LOGO,
    MODEL_REGISTRY,
    VECTOR_DIM,
)
from core.contracts import ElementLayer
from core.models.registry import get_embedder_clip, get_embedder_dino, registry_snapshot
from core.storage import keyword_store, minio_gateway, vector_gateway
from config import MINIO_BUCKET_ELEMENTS
from core.models.base import fingerprint
from config import is_real_capability
from database import NoFilterSession
from model import Element, ModelVer
from utils import dedupe_keep_order, element_crop_bbox, resolve_element_pixels

logger = logging.getLogger(__name__)


def ensure_model_registry() -> None:
    """把 config.MODEL_REGISTRY 落进 model_ver（幂等）。"""
    s = NoFilterSession()
    try:
        for row in registry_snapshot():
            exists = s.get(ModelVer, row["registry_key"])
            if exists is None:
                s.add(ModelVer(**row))
            else:
                exists.model_id = row["model_id"]
                exists.dim = row["dim"]
                exists.metric = row["metric"]
                exists.version = row["version"]
                exists.is_stub = row["is_stub"]
                exists.is_active = True
        s.commit()
        logger.info("model_ver 注册表已刷新：%d 项（dim 锁 %d）", len(registry_snapshot()), VECTOR_DIM)
    finally:
        s.close()


def active_version(registry_key: str) -> str:
    s = NoFilterSession()
    try:
        row = s.get(ModelVer, registry_key)
        return row.version if row else MODEL_REGISTRY.get(registry_key, {}).get("version", "unknown")
    finally:
        s.close()


def embed_elements(layers: List[ElementLayer]) -> Dict[str, int]:
    """双塔入库 + 词账登记。返回各 collection 写入计数（含 skipped_* 诚实计数）。

    ★ 计数字典除 collection 名外还含 `skipped_no_pixels` / `skipped_embed_failed`：
      这两个数**必须**冒泡到 BatchSummary 与 UI。元素被跳过 = 该元素没有向量、
      不参与检索、不可能产生证据 —— 如果只报"入库成功 N 条"，批次看起来就是绿的，
      而实际闭环根本没跑（这正是"27 元素 / 0 证据"那轮被误读成召回能力差的原因）。
    """
    dino, clip = get_embedder_dino(), get_embedder_clip()
    vec = vector_gateway()
    store = minio_gateway()
    kw = keyword_store()
    counts = {COLL_DINO: 0, COLL_CLIP: 0, COLL_LOGO: 0,
              "skipped_no_pixels": 0, "skipped_embed_failed": 0, "embedded_ids": []}
    dino_ver, clip_ver = active_version("embed_dino"), active_version("embed_clip")

    for layer in layers:
        # 幂等指纹：像素产物 key（内容寻址）+ 模型版本 —— 换模型必然产生新指纹 → 触发重刷
        fp_dino = fingerprint(layer.rgba_key or layer.element_id, dino_ver)
        fp_clip = fingerprint(layer.rgba_key or layer.element_id, layer.description, clip_ver)

        # 真模型模式下**绝不把伪指纹留在内存 layer 上**（只落 DB 当幂等/重刷键）。
        # 反例（真踩过）：这里顺手赋了值，同一次运行内刚入库的元素就带着伪指纹，
        # 检索侧 _query_vector 于是拿 pseudo_vector(伪指纹) 去查库里刚写进去的**真向量**，
        # 相似度恒 ~0 → 自查不中、全员乱序，现象和"模型召回差"一模一样，极难归因。
        # 实测：入库后 peek 到的向量与直接 embed 的向量 cos=1.0，但查询向量 cos=0.019。
        if not (is_real_capability("embed_dino") and is_real_capability("embed_clip")):
            layer.dino_fingerprint, layer.clip_fingerprint = fp_dino, fp_clip

        # mock 模式下 key 恰好是 mock_root 下的相对路径，所以早前那句
        #   `store.local_path(...) or rgba_key`
        # 在本地"看起来能跑"，换到容器里（cwd ≠ mock_root）就变成把 key 当路径
        # 递给模型服务。这里显式区分两种情况：key 真的能在 cwd 下读到（合成素材
        # 的常见形态）就用它；否则 resolve 会给出**明确的**缺产物错误而不是模糊的
        # "文件不存在"。绝不静默兜底成 key。
        try:
            src = (layer.rgba_key if (layer.rgba_key and Path(str(layer.rgba_key)).exists())
                   else resolve_element_pixels(layer.rgba_key))
        except FileNotFoundError as exc:
            # 该元素没有可送的像素产物（常见原因：伪 OCR / 伪人体解析造的假框，
            # 或分割服务判定该区域 mask 面积过低拒绝出图）。
            # ★ 只能跳过**这一个元素**，绝不让异常冒到 pipeline.handle()：
            #   那里是 asset 粒度的 try —— 一个假框会把这张图**所有**元素的
            #   入库与检索一起带走，于是"元素落库 27 条、证据 0 条"。
            counts["skipped_no_pixels"] += 1
            layer.extra = dict(layer.extra or {}, pixels_degraded=True,
                               degraded_reason=str(exc))
            _mark_pixels_degraded(layer.element_id, str(exc))
            logger.warning("元素 %s 跳过入库（无像素产物，category=%s，来源路=%s）：%s",
                           layer.element_id, layer.category, layer.source_path, exc)
            continue
        # ★ 送检 bbox 必须按**送进去那份像素自己的坐标系**给：
        #   rgba_key 指向的是 bbox 裁切后的子图（尺寸 = w×h），不是原图。
        #   直接拿原图 bbox 去裁子图会裁到图外 → 服务 400 → 元素静默漏入库。
        bbox_t = element_crop_bbox(layer.rgba_key,
                                  (layer.bbox.x, layer.bbox.y, layer.bbox.w, layer.bbox.h))

        # ★ "有像素文件"≠"有内容"。伪 OCR 常在高置信下框出图里**根本没有东西**的区域
        #   （153 实测：conf=0.94 / brand=Shutterstock 的"水印文字"，裁出来纯色 std=0）。
        #   这种子图照样能过 rgba_key 非空这道闸，进库后被真双塔编成同一类"空白向量"，
        #   彼此 cos≈1.0 → 相似度失真（就是 _degenerate_check 报的那种塌缩），
        #   还会带着高置信品牌标签出现在 UI 最前面，比"没有产物"更容易骗过人。
        #   空白区域不进向量库，并在台账上写明原因。
        blank = _blankness_of(src, (layer.bbox.x, layer.bbox.y,
                                    layer.bbox.w, layer.bbox.h))
        if blank is not None and blank <= BLANK_STD_THRESHOLD:
            counts["skipped_no_pixels"] += 1
            reason = (f"元素子图近乎空白（有效像素标准差 {blank:.2f} ≤ "
                      f"{BLANK_STD_THRESHOLD}），无视觉内容可编码")
            layer.extra = dict(layer.extra or {}, pixels_degraded=True,
                               degraded_reason=reason)
            _mark_pixels_degraded(layer.element_id, reason)
            logger.warning("元素 %s 跳过入库（子图空白，category=%s，brand=%r，conf=%.2f，"
                           "来源路=%s）：%s", layer.element_id, layer.category,
                           layer.brand, layer.conf, layer.source_path, reason)
            continue

        scalars = {
            "category": layer.category,
            "brand": layer.brand,
            "batch_id": layer.batch_id,
            "source_domain": layer.source_domain,
            "is_copyright_stock": layer.is_copyright_stock,
            "crop_ratio": layer.crop_ratio,
            "license_status": layer.license_status,
            # 候选侧的"可核对身份"随向量一起存：检索命中时不必回表就能说出
            # "这个候选是哪个品牌、像素产物在哪个 key"。底库参照由 seed_pool 补全，
            # 但池外候选（重复入库的历史元素）也要能举证，否则 UI 只能显示一串 id。
            "element_rgba_key": layer.rgba_key,
            "created_ts": int(time.time()),
        }
        try:
            vec.upsert(COLL_DINO, layer.element_id, dino.embed_image(src, bbox_t), scalars)
            counts[COLL_DINO] += 1
            clip_scalars = dict(scalars, text_queryable=bool(layer.description or layer.ocr_text))
            vec.upsert(COLL_CLIP, layer.element_id,
                       clip.embed_image(src, bbox_t, caption=layer.description or layer.ocr_text), clip_scalars)
            counts[COLL_CLIP] += 1
        except Exception as exc:
            counts["skipped_embed_failed"] += 1
            logger.error("元素 %s 向量入库失败（只重跑该元素，§5.5）：%s", layer.element_id, exc)
            continue

        # 商标元素进 logo 自注册库（种子池主线）
        if layer.category == "标识" and layer.brand:
            vec.upsert(COLL_LOGO, f"{layer.brand}#{layer.element_id}",
                       clip.embed_image(src, bbox_t, caption=layer.brand),
                       {"brand": layer.brand, "reg_no": "", "class": layer.category, "region": "CN"})
            counts[COLL_LOGO] += 1

        # 词账登记：水印编号 / EXIF stock-id / 图库 ID（向量必翻车的场景由此兜底）
        # ★ 这里刻意**不叫 text**：上面 `text = embed_text(...)` 是本函数的主变量，
        #   循环变量同名会把整个函数作用域里的 text 变成局部名，
        #   导致向量入库那条表达式 UnboundLocalError（真踩过，报错信息还很不显眼）。
        for doc_id, body_text in [t for t in dedupe_keep_order([
            (f"wm:{layer.element_id}", layer.watermark_no),
            (f"brand:{layer.element_id}", layer.brand),
            (f"domain:{layer.element_id}", layer.source_domain),
        ]) if t[1]]:
            kw.index(doc_id, body_text, {"element_id": layer.element_id, "batch_id": layer.batch_id})

        _update_fingerprints(layer.element_id, fp_dino, fp_clip)
        counts["embedded_ids"].append(layer.element_id)

    vec.save_mock()
    logger.info("特征入库：%s（dim=%d metric=COSINE，幂等键 sha256+model_ver，候选 %d）",
                counts, VECTOR_DIM, len(layers))
    return counts


def index_seed_pool(seeds: List[dict]) -> int:
    """种子池入库（P1 阶段主线，先解决数据门禁 R1）。

    seed = {"logo_id","brand","image_path","description","reg_no","class","region"}
    外部图库反查不可用（403/TLS）→ **自建 ≥5k 样图入库**是检索覆盖率的决定因素，
    不是 embedding 决定的。
    """
    vec = vector_gateway()
    clip = get_embedder_clip()
    n = 0
    for seed in seeds:
        vec.upsert(COLL_LOGO, seed["logo_id"],
                   clip.embed_image(seed["image_path"], caption=seed.get("description", seed.get("brand", ""))),
                   {"brand": seed.get("brand", ""), "reg_no": seed.get("reg_no", ""),
                    "class": seed.get("class", "标识"), "region": seed.get("region", "CN")})
        n += 1
    vec.save_mock()
    logger.info("种子池入库 %d 条（R1：数据门禁优先于算法优化）", n)
    return n


# 有效像素的标准差低于此值 → 判为"空白子图"（纯色/纯白）。
# 取 2.0：真元素子图（哪怕整块同色 logo）实测 std 在 8 以上；
# 空白/纯白区实测 0.00。留一个数量级的余量，避免把扁平色 logo 误杀。
BLANK_STD_THRESHOLD = 2.0


def _blankness_of(path: str, bbox: tuple = ()):
    """元素"有效像素"（alpha>8）的 RGB 标准差；读不出来返回 None（不拦）。

    用 alpha 过滤：RGBA 子图里 mask 外的区域恒为透明，若把它们算进来，
    任何 mask 元素都会被判成"高方差有内容"，这道闸就形同虚设。

    ★ bbox 兜底：像素产物有两种形态 ——
      · L2 落盘的 `{batch}/{element}/rgba.png` 是 **bbox 裁切后**的子图（满幅即元素）
      · SAM2 服务侧回传的是**整图尺寸**、mask 外透明的 RGBA
      对后者只裁 bbox 会裁到图外 → 退化成按有效像素统计（alpha 已足够定位元素）。
    """
    try:
        import numpy as np
        from PIL import Image

        with Image.open(path) as im:
            arr = np.asarray(im.convert("RGBA"), dtype="float32")
        h, w = arr.shape[:2]
        if bbox and len(bbox) == 4:
            x, y, bw, bh = (int(round(float(v))) for v in bbox)
            x1, y1 = max(0, x), max(0, y)
            x2, y2 = min(w, x + bw), min(h, y + bh)
            if (x2 - x1) * (y2 - y1) >= 16:        # bbox 在图内才用它裁
                arr = arr[y1:y2, x1:x2]
                h, w = arr.shape[:2]
        mask = arr[..., 3] > 8
        if not mask.any():
            return 0.0
        rgb = arr[..., :3][mask]
        return float(np.std(rgb))
    except Exception:             # 依赖缺失/图损坏 → 不拦，交给后续 embed 自己报错
        return None


def _mark_pixels_degraded(element_id: str, reason: str) -> None:
    """在事实账上标记"该元素没有真像素产物"（UI 明示"不可判同"，不静默）。"""
    s = NoFilterSession()
    try:
        row = s.get(Element, element_id)
        if row is not None:
            row.pixels_degraded = True
            row.pixels_note = (reason or "")[:500]
            s.commit()
    except Exception as exc:      # 标记失败只是少一条展示信息，不能盖住主流程结论
        s.rollback()
        logger.warning("标记 pixels_degraded 失败 element=%s：%s", element_id, exc)
    finally:
        s.close()


def _update_fingerprints(element_id: str, fp_dino: str, fp_clip: str) -> None:
    s = NoFilterSession()
    try:
        row = s.get(Element, element_id)
        if row:
            row.dino_fingerprint, row.clip_fingerprint = fp_dino, fp_clip
            s.commit()
    except Exception:
        s.rollback()
    finally:
        s.close()
