"""底库候选池：把"参照物"喂进 L3 检索的 seed_pool（§6 候选元数据来源）。

★ 为什么必须有这一层（153 上暴露的真实缺陷）：
  retrieve_element 的候选元数据来源只有 `seed_pool`：
      cand_layer = seed_pool.get(cand_id) or (hit.meta if hit else {})
  seed_pool 为空时，cand_layer 恒是 `{}` → 每条证据都退化成
      source_url = "seed://<element_id>"   domain = ""
  也就是**库里明明躺着 27 条带真实来源的品牌参照**
  （nike→gettyimages.com/24817503、starbucks→shutterstock.com/3310726844、
  cocacola→visualchina.com/VCG41N），检索结果里却一条都看不到，
  法务/产品打开证据只会看到一串 `seed://e_xxxx`。
  现象是"检索能出分，但没有可核对来源" —— 看起来像模型不行，其实是候选池空。

口径：
  · 底库 = 事实账里 `batch_id == "ref_brands"` 的元素行（由 08_seed_real_brands.py 写入）
  · `source_url` 不在 element 表里（表结构没有这一列），存在向量库的标量 meta 上
    → 从向量库补，取不到就留空，**不编造 URL**
  · 只读；每次调用现查（批次跑完底库也允许增删，不做进程内缓存）
"""
from __future__ import annotations

import logging
from typing import Dict, Optional

from sqlalchemy import select

from config import COLL_CLIP, COLL_DINO
from core.contracts import BBox, ElementLayer
from database import NoFilterSession
from model import Element

logger = logging.getLogger(__name__)

REF_BATCH = "ref_brands"


def load_reference_pool(collections: tuple = (COLL_DINO, COLL_CLIP)) -> Dict[str, ElementLayer]:
    """底库元素 → `{element_id: ElementLayer}`，供 retrieve_batch 当候选池。"""
    s = NoFilterSession()
    try:
        rows = s.scalars(                       # noqa: S604  只读底库，参数恒为常量
            select(Element).where(Element.batch_id == REF_BATCH)).all()
    finally:
        s.close()
    if not rows:
        logger.warning("底库为空（element 表里没有 batch_id=%s 的行）—— "
                       "检索只会拿到 seed:// 占位来源，先跑 scripts/08_seed_real_brands.py",
                       REF_BATCH)
        return {}

    srcs = _reference_sources(collections)
    pool: Dict[str, ElementLayer] = {}
    for r in rows:
        try:
            bbox = BBox(**(r.bbox or {"x": 0, "y": 0, "w": 1, "h": 1}))
        except Exception:                      # noqa: BLE001  脏 bbox 不该带走整条底库
            bbox = BBox(x=0, y=0, w=1, h=1)
        pool[r.element_id] = ElementLayer(
            element_id=r.element_id, asset_id=r.asset_id, batch_id=r.batch_id,
            category=r.category, bbox=bbox, crop_ratio=r.crop_ratio or 0.0,
            conf=r.conf or 0.0, source_path=r.source_path or "logo",
            mask_key=r.mask_key or "", rgba_key=r.rgba_key or "",
            brand=r.brand or "",
            # 底库元素的 source_domain 列是空的（08_seed 只把域名写进向量 meta），
            # 所以先取事实账、取不到再用向量 meta 补 —— 否则证据的 domain 恒空。
            source_domain=r.source_domain or srcs.get(r.element_id, {}).get("domain", ""),
            is_copyright_stock=bool(r.is_copyright_stock),
            license_status=r.license_status or "unknown",
            extra={"reference": True,
                   "source_url": srcs.get(r.element_id, {}).get("source_url", ""),
                   # 候选缩略图 = 底库参照自己的像素产物（真品牌图，不是占位数字）。
                   # 用户在验收时明确要过："图谱化展示一定是实际的品牌图像素材"。
                   "candidate_thumbnail_key": r.rgba_key or ""},
        )
    logger.info("底库候选池就绪：%d 条（含真实来源 %d 条）",
                len(pool), sum(1 for v in srcs.values() if v.get("source_url")))
    return pool


def _reference_sources(collections: tuple) -> Dict[str, Dict[str, str]]:
    """从向量库标量 meta 里捞参照物的举证信息（element 表没有 source_url 这一列）。

    取 `{element_id: {"source_url","domain"}}`，不是只取 url ——
    证据表的 `domain` 列在界面上就是"这条命中来自哪个图库"，
    只在 source_url 里出现的话，域名那列会一直空着。
    """
    from core.storage import vector_gateway

    vec = vector_gateway()
    found: Dict[str, Dict[str, str]] = {}
    for coll in collections:
        try:
            hits = vec.search(coll, _probe_vector(), top_k=max(vec.count(coll), 1))
        except Exception as exc:               # noqa: BLE001  探测失败只影响举证列
            logger.warning("底库来源探测失败 %s：%s", coll, exc)
            continue
        for h in hits:
            meta = h.get("meta") or {}
            info = {"source_url": str(meta.get("source_url") or ""),
                    "domain": str(meta.get("source_domain") or meta.get("domain") or "")}
            if any(info.values()) and h["id"] not in found:
                found[h["id"]] = info
    return found


def _probe_vector():
    """只为"把整个 collection 拉回来读 meta"用的方向向量（内容不参与判分）。"""
    from config import VECTOR_DIM

    v = [0.0] * VECTOR_DIM
    v[0] = 1.0
    return v


def reference_source_url(cand_id: str, cand_layer: Optional[ElementLayer]) -> str:
    """候选的可核对来源；非参照物候选返回 ""（由调用方决定兜底显示）。"""
    if isinstance(cand_layer, ElementLayer):
        return str((cand_layer.extra or {}).get("source_url", ""))
    if isinstance(cand_layer, dict):
        return str(cand_layer.get("source_url", ""))
    return ""
