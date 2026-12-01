"""L2 分解：三路证据合并 → ElementLayer（技术方案 §8 / §3.1）。

★ 本模块是全项目最容易跑偏的地方，口径写死在代码里（§3.1）：
  **L2「多模态分解」不是 VLM 任务。** VLM 给不出可用于反查的稳定 bbox/mask，
  也过不了"逐个元素独立送检"的下游契约 → **几何交给专家模型，语义交给 VLM**。
  · 几何：Grounding DINO（出框）+ SAM 2（出掩膜）+ PaddleOCR（水印文字）+ PeopleSerif（人体）
  · 语义：VLM/LLM 只补 description/rationale，**不在关键路径**（llm_gateway 关闭时零影响）

三路证据合并规则（去重靠 IoU + 面积包含）：
  1. 同位置重复元素按 IoU>0.6 合并，保留 conf 高者，source_path 记录来源路；
  2. OCR 命中的水印文字**优先级最高**（水印编号是词账精确匹配与第三方证据的来源，不能被大框吃掉）；
  3. 人体解析只在"人物"框内派生子元素，且**绝不做身份识别**。
"""
from __future__ import annotations

import json
import logging
import os
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from sqlalchemy import select

from config import (
    MINIO_BUCKET_CROPS,
    MINIO_BUCKET_ELEMENTS,
    MINIO_BUCKET_ORIGINALS,
    MODEL_REGISTRY,
)
from contexts import ctx_batch_id
from core.contracts import BBox, ElementLayer
from core.models.registry import (
    get_body,
    get_detector,
    get_ocr,
    get_segmenter,
)
from core.storage import minio_gateway
from database import NoFilterSession
from model import Asset, Batch, Element
from utils import asset_pixels, element_object_key, generate_id, new_run_id, sha256_bytes

logger = logging.getLogger(__name__)

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff")
IOU_MERGE = 0.60


# =========================================================================
# L1：批次台账 + 原图入库（sha256 幂等）
# =========================================================================
def create_batch(name: str, zip_bytes: Optional[bytes] = None) -> str:
    batch_id = generate_id("b_")
    ctx_batch_id.set(batch_id)
    store = minio_gateway()
    zip_key = ""
    if zip_bytes:
        zip_key = store.put_content(MINIO_BUCKET_ORIGINALS, zip_bytes, f"{name}.zip", "application/zip")
    s = NoFilterSession()
    try:
        s.add(Batch(batch_id=batch_id, name=name, zip_key=zip_key, state="queued"))
        s.commit()
    finally:
        s.close()
    logger.info("L1 批次建账：%s（%s）", batch_id, name)
    return batch_id


def ingest_zip(batch_id: str, zip_path_or_bytes) -> List[str]:
    """解包 → 每张图落 MinIO（内容寻址幂等）→ 写 asset 台账。返回 asset_id 列表。"""
    store = minio_gateway()
    payload = zip_path_or_bytes
    if isinstance(payload, (str, Path)):
        payload = Path(payload).read_bytes()
    asset_ids: List[str] = []
    seen_sha: set = set()
    with zipfile.ZipFile(__import__("io").BytesIO(payload)) as zf:
        for info in zf.infolist():
            if info.is_dir() or not info.filename.lower().endswith(IMAGE_EXTS):
                continue
            raw = zf.read(info)
            sha = sha256_bytes(raw)
            if sha in seen_sha:          # 批次内同图直接跳过（幂等）
                logger.info("跳过重复素材（批次内同 sha256）：%s", info.filename)
                continue
            seen_sha.add(sha)
            key = store.put_content(MINIO_BUCKET_ORIGINALS, raw, os.path.basename(info.filename), "image/jpeg")
            w, h = _probe_size(raw)
            exif = _probe_exif(raw, info.filename)
            asset_id = generate_id("a_")
            asset_ids.append(asset_id)
            s = NoFilterSession()
            try:
                s.add(Asset(asset_id=asset_id, batch_id=batch_id, filename=info.filename,
                            sha256=sha, object_key=key, width=w, height=h, exif=exif))
                b = s.get(Batch, batch_id)
                if b:
                    b.asset_total = (b.asset_total or 0) + 1
                    b.state = "running"
                s.commit()
            finally:
                s.close()
    logger.info("L1 入册完成：batch=%s assets=%d", batch_id, len(asset_ids))
    return asset_ids


# =========================================================================
# L2：三路证据合并分解
# =========================================================================
def decompose_asset(asset_id: str, run_id: Optional[str] = None) -> List[ElementLayer]:
    run_id = run_id or new_run_id()
    s = NoFilterSession()
    try:
        asset = s.get(Asset, asset_id)
        if asset is None:
            raise ValueError(f"asset 不存在：{asset_id}")
        batch_id, object_key_ = asset.batch_id, asset.object_key
        w, h = asset.width or 1200, asset.height or 800
        exif = dict(asset.exif or {})
    finally:
        s.close()

    store = minio_gateway()
    # 给模型一个"可读路径"：mock 模式下就是本地文件；真 MinIO 会先落到临时文件
    local = store.local_path(MINIO_BUCKET_ORIGINALS, object_key_) or object_key_

    detector, segmenter, ocr, body = get_detector(), get_segmenter(), get_ocr(), get_body()

    # --- 路 1：开放词汇检测 + 分割（DINO → SAM2）
    boxes = detector.detect(local, _prompts_from_exif(exif), width=w, height=h)
    try:
        seg_items = segmenter.segment(local, boxes, width=w, height=h)
    except Exception as exc:      # noqa: BLE001
        # 真分割服务挂了一次不该带走整张图：退化成"只有检测框"。
        # 后续 render 会显式失败或画退化矩形，账上留得下痕迹，
        # 而不是让 decompose 抛错 → 这张图 0 元素 → 看起来像"模型没召回"。
        logger.error("L2 分割失败 asset=%s（退化到检测框，%d 个候选保留）：%s",
                     asset_id, len(boxes), exc)
        seg_items = [{**b_, "mask_rle": {"kind": "none", "feather_px": 0}} for b_ in boxes]

    # --- 路 2：OCR（水印文字 + 角标）
    ocr_items = ocr.read(local, width=w, height=h)

    # --- 路 3：人体解析（只在人物框内派生，不做身份识别）
    body_items: List[dict] = []
    for it in seg_items:
        if it.get("category") == "人物":
            body_items.extend(body.parse(local, it["bbox"]))

    candidates = _merge_three_paths(seg_items + ocr_items, body_items)

    # 元素子图的底色来源。正常就是模型读到的那张 local；
    # 若 local 只是对象存储 key（真 MinIO 模式）再按 asset 反查一次。
    source_local = local if local and os.path.exists(local) else asset_pixels(asset_id)
    if not source_local:
        logger.warning("L2 原图像素不可达 asset=%s —— 元素图层将退化为纯色，"
                       "其向量不可用于相似度判同", asset_id)

    layers: List[ElementLayer] = []
    for cand in candidates:
        layer = _persist_element(cand, asset_id, batch_id, w, h, exif, run_id, segmenter,
                                 source_local)
        layers.append(layer)
    logger.info("L2 分解完成：asset=%s elements=%d（dino=%d ocr=%d body=%d）",
                asset_id, len(layers), len(seg_items), len(ocr_items), len(body_items))
    return layers


def _merge_three_paths(main_items: List[dict], body_items: List[dict]) -> List[dict]:
    """三路合并去重（模块头注释的规则 1~3）。"""
    kept: List[dict] = []
    for item in main_items:
        bb = BBox(**item["bbox"])
        merged_into = None
        for i, exist in enumerate(kept):
            eb = BBox(**exist["bbox"])
            if eb.iou(bb) > IOU_MERGE:
                # 规则 2：水印文字不被吃掉 —— 谁 conf 高留谁，但水印优先保留
                if exist.get("category") == "水印文字" and item.get("category") != "水印文字":
                    merged_into = i
                    break
                if item.get("conf", 0) > exist.get("conf", 0):
                    item["source_path"] = f"{exist.get('source_path','text')}+{item.get('source_path','text')}"
                    kept[i] = item
                merged_into = i
                break
        if merged_into is None:
            kept.append(item)

    # 规则 3：人体部位作为子元素附加（保留父框信息，identifier 恒为 none）
    for part in body_items:
        part = dict(part)
        part["parent_bbox"] = part["bbox"]
        part["is_subpart"] = True
        kept.append(part)
    kept.sort(key=lambda d: (d.get("category") != "水印文字", -d.get("conf", 0)))
    return kept


def _fallback_renderer(segmenter):
    """为"没有真 mask"的元素选渲染器。

    真 SAM2（HttpSAM2）在缺 mask 时会**显式拒绝**出图（它只能回传服务侧算好的
    mask×原图）。这是对的——但只适用于"该有 mask 却没拿到"的路 1 元素。
    路 2/3（OCR、人体部位）本来就出不了 mask，走真渲染器等于必然失败，
    于是这些元素永远进不了向量库。这里给它们换伪渲染器：
    画 bbox 矩形 alpha × **原图真实像素**，像素真实、轮廓近似，
    台账用 renderer 字段留痕（不让它看起来像真分割产物）。
    """
    # 判定用正向白名单（"哪些渲染器缺 mask 会显式失败"），而不是类名前缀嗅探：
    # 类名前缀一旦改名，这里会**静默**把真 SAM2 换成矩形近似，真 mask 白算了。
    if not getattr(segmenter, "REQUIRES_SERVICE_RGBA", False):
        return segmenter          # 本来就能自己出图（伪渲染器），直接用
    from core.models.stub_sam2 import StubSAM2

    logger.info("元素缺真 mask（OCR/人体路）→ 用 bbox 矩形近似出图（真像素×矩形 alpha）")
    return StubSAM2()


def _persist_element(cand: dict, asset_id: str, batch_id: str, img_w: int, img_h: int,
                     exif: dict, run_id: str, segmenter,
                     source_local: str = "") -> ElementLayer:
    element_id = generate_id("e_")
    bbox = BBox(**cand["bbox"])
    crop_ratio = round(bbox.area / max(1.0, float(img_w * img_h)), 6)
    category = cand.get("category", "背景图")
    store = minio_gateway()

    # 真写 mask / RGBA PNG（演示与前端画布有可视产物）
    tmp_dir = Path("files/tmp"); tmp_dir.mkdir(parents=True, exist_ok=True)
    mask_local = str(tmp_dir / f"{element_id}_mask.png")
    rgba_local = str(tmp_dir / f"{element_id}_rgba.png")
    try:
        # 分割产物只在"路 1（DINO→SAM2）"的元素上存在；OCR / 人体部位两条路
        # 本来就没有 mask（ detector 与 body parser 不产 mask_rle）。
        # 缺 mask 时退化成 bbox 矩形图层：前端照样能画出这个元素，
        # 而不是整条分解链被一个可选的可视产物打断。
        drawable = cand if "mask_rle" in cand else {**cand, "mask_rle": {"feather_px": 0}}
        # ★ 没有真 mask 的元素（OCR 水印路 / 人体部位路）不能送真 SAM2 去出图：
        #   HttpSAM2 的 rgba 是「去服务侧取 SAM2 算好的那张 mask×原图」，无 mask
        #   就没有 rgba_key 可取 → 它按红线显式抛错（真像素缺失不回退纯色）。
        #   后果是 rgba_key="" → 该元素进不了向量库 → 检索报「元素没有像素产物」，
        #   而 UI 的 Top1 按 final_score 排序恰恰会把这些元素排到前面（水印文字
        #   conf 最高），于是"界面点第一个就报错"（实测批次 b_e93cc61f：9 元素
        #   2 个无像素，都是 ocr 路）。
        #   这类元素的正确产物是**原图真实像素 × bbox 矩形 alpha** —— 用伪渲染器
        #   画矩形即可：像素是真的（不污染相似度，纯色才是污染源），轮廓是近似的。
        renderer = segmenter if "mask_rle" in cand else _fallback_renderer(segmenter)
        renderer.render_mask_png(drawable, mask_local)
        # source_local = 原图本地路径。元素子图必须是**原图真实像素** × mask：
        # 涂纯色会让真双塔把所有元素向量压成同一点（cos=1.0），检索直接失效。
        try:
            renderer.render_rgba_png(drawable, rgba_local, source_path=source_local)
        except TypeError:
            # 兼容只认 (item, out_path) 的分割器实现（deploy/sam2 真实服务同签名）
            renderer.render_rgba_png(drawable, rgba_local)
        mask_key = store.put_file(MINIO_BUCKET_ELEMENTS, element_object_key(batch_id, element_id, "mask.png"),
                                  mask_local)
        rgba_key = store.put_file(MINIO_BUCKET_ELEMENTS, element_object_key(batch_id, element_id, "rgba.png"),
                                  rgba_local)
    except Exception as exc:      # 渲染失败不阻塞分解（缺像素产物，向量与台账照常）
        logger.warning("元素像素产物写入失败 %s（category=%s）：%s",
                       element_id, category, exc)
        mask_key = rgba_key = ""

    ocr_text = cand.get("text", "")
    watermark_no = cand.get("watermark_no", "")
    brand = _brand_from_text(ocr_text) or exif.get("stock_brand", "")

    layer = ElementLayer(
        element_id=element_id, asset_id=asset_id, batch_id=batch_id,
        category=category, bbox=bbox, crop_ratio=crop_ratio,
        source_path=cand.get("source_path", "text"), conf=float(cand.get("conf", 0.0)),
        mask_key=mask_key, rgba_key=rgba_key,
        brand=brand, source_domain=exif.get("source_domain", ""),
        is_copyright_stock=bool(exif.get("is_copyright_stock", False)),
        license_status=exif.get("license_status", "unknown"),
        ocr_text=ocr_text, watermark_no=watermark_no,
        extra={"run_id": run_id, "detectors": {k: v for k, v in cand.items()
               if k in ("detector", "segmenter", "ocr", "parser")}},
    )
    _semantic_layer(layer)      # VLM 用途①（可裁剪）

    s = NoFilterSession()
    try:
        s.add(Element(
            element_id=element_id, asset_id=asset_id, batch_id=batch_id, category=category,
            bbox=bbox.model_dump(), mask_key=mask_key, rgba_key=rgba_key,
            source_path=layer.source_path, conf=layer.conf, crop_ratio=crop_ratio,
            brand=brand, source_domain=layer.source_domain,
            is_copyright_stock=layer.is_copyright_stock, license_status=layer.license_status,
        ))
        s.commit()
    finally:
        s.close()
    return layer


def _semantic_layer(layer: ElementLayer) -> None:
    """VLM 用途①：中文语义描述。网关关闭时返回确定性文本，**不在关键路径**。"""
    from core.storage import llm_gateway

    try:
        layer.description = llm_gateway().describe_element(
            layer.category, layer.ocr_text, layer.brand)
    except Exception as exc:
        logger.debug("语义层降级（不影响主链路）：%s", exc)
        layer.description = layer.category


# ---------------------------------------------------------------------------
# 默认闭集 prompt（五类元素各留一个抓手）。
# ★ 刻意**不含 `background scene`**：真 Grounding DINO 对它几乎必然回一个铺满全图的框，
#   且 conf 常高于真目标框（nike 素材实测 0.557 > brand logo 0.510）。
#   背景图层对版权反查没有信息量（它就是原图本身），却会在合并阶段干扰真元素，
#   所以从源头不提这个短语。需要背景图层时把它加回来即可（HTTP 客户端已会过滤整图框）。
DEFAULT_PROMPTS: List[str] = [
    "logo", "brand logo", "trademark symbol",
    "watermark text", "text overlay",
    "person", "product object",
]


def _prompts_from_exif(exif: dict) -> List[str]:
    """默认闭集 prompt；EXIF 里带了图库/品牌线索时追加**品牌名限定**短语。

    ★ 为什么品牌名要嵌进短语本体而不是只追加一条：
      `brand logo trademark` 这种通用短语对"某个具体品牌的 logo"区分度很低
      （它会把画面里所有文字块都框成"品牌标识"），
      而 `nike logo` 这种品牌限定短语在 nike 素材上给出 top1（0.381~0.605）。
      检索侧靠双塔向量补精度，检测侧靠品牌短语保证"主目标至少被框住一次"。
    """
    prompts = list(DEFAULT_PROMPTS)
    brand = str(exif.get("stock_brand") or "").strip()
    if brand:
        prompts.insert(0, f"{brand} logo")
        prompts.insert(1, f"{brand} trademark symbol")
    return prompts


def _brand_from_text(text: str) -> str:
    low = (text or "").lower()
    for key, brand in (("getty", "Getty Images"), ("shutterstock", "Shutterstock"),
                       ("visual", "视觉中国"), ("adobestock", "Adobe Stock"), ("istock", "iStock")):
        if key in low:
            return brand
    return ""


def _probe_size(raw: bytes) -> Tuple[int, int]:
    try:
        from io import BytesIO

        from PIL import Image

        with Image.open(BytesIO(raw)) as im:
            return int(im.width), int(im.height)
    except Exception:
        return 1200, 800


def _probe_exif(raw: bytes, filename: str) -> dict:
    """EXIF/stock-id 抽取 → 词账的精确匹配对象（§6）。"""
    out: Dict[str, object] = {"filename": os.path.basename(filename)}
    try:
        from io import BytesIO

        from PIL import Image

        with Image.open(BytesIO(raw)) as im:
            for k, v in dict(im.getexif()).items():
                out[f"exif_{k}"] = str(v)[:200]
    except Exception:
        pass
    import re

    m = re.search(r"(getty|shutterstock|visual|adobe|istock)[-_ ]?(\d{4,})", filename.lower())
    if m:
        out["stock_brand"] = _brand_from_text(m.group(1))
        out["stock_id"] = m.group(2)
        out["is_copyright_stock"] = True
        out["source_domain"] = f"{m.group(1)}.com"
        out["license_status"] = "unknown"
    return out
