"""L3 混合检索（§6）：先拆后搜 → 双路召回 → RRF → 几何校验 → 域名归类 → 组合打分。

        元素图层
         ├─ 全局支路  DINOv2(1024) ─┐
         │                          ├─ Milvus 两 collection 各取 top-K → RRF(k=60) 融合
         │            Chinese-CLIP ─┘
         │                              ↓
         │                        EfficientLoFTR 几何校验 → 内点数 / 几何一致率
         │                              ↓
         └─ 域名支路  候选 URL → 域名分类器{版权图库|社媒|新闻|其他}
                                      ↓
                最终分 = 检索相似度 × 几何一致率 + 元数据加分 + 水印加分
                                      ↓
                高/中/低 + Evidence 对象 + CSV；灰色带(0.70–0.90) → 交 Agent 换查法

为什么必须**双路而非加权**：合成图上的失败模式不同源 ——
DINOv2 栽在"字标仿冒/矢量重绘"，CLIP 栽在"改色/裁剪"；两路互补优于单路加权，且换单索引成本低。
词账（水印编号/EXIF stock-id/图库 ID 精确匹配）走 RRF 融合而非加权：纯向量对"型号/编号"必翻车。
"""
from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple

from config import (
    COLL_CLIP,
    COLL_DINO,
    COLL_LOGO,
    GEO_INLIER_MIN,
    GEO_MATCH_MIN,
    GRAY_BAND_HIGH,
    GRAY_BAND_LOW,
    METADATA_BONUS,
    RECALL_TOP_K,
    RISK_HIGH_TH,
    RISK_MID_TH,
    RRF_K,
    WATERMARK_BONUS,
)
from core.contracts import ElementLayer, Evidence, GeoCheck, RecallHit, RetrievalResult, RiskLevel
from core.models.registry import get_embedder_clip, get_embedder_dino, get_matcher
from core.models.stub_ocr import classify_domain
from core.storage import keyword_store, llm_gateway, vector_gateway
from utils import generate_id, rrf_fuse

logger = logging.getLogger(__name__)


# =========================================================================
# ① 双路召回
# =========================================================================
def dual_recall(layer: ElementLayer, top_k: int = RECALL_TOP_K,
                expr: str = "") -> Tuple[List[RecallHit], List[RecallHit], int]:
    """DINOv2 路 + Chinese-CLIP 路各取 top-K。返回 (dino_hits, clip_hits, 比对次数)。"""
    vec = vector_gateway()
    dino_emb = _query_vector(layer, "dino")
    clip_emb = _query_vector(layer, "clip")

    raw_dino = vec.search(COLL_DINO, dino_emb, top_k=top_k, expr=expr)
    raw_clip = vec.search(COLL_CLIP, clip_emb, top_k=top_k, expr=expr)
    dino_hits = [RecallHit(element_id=h["id"], collection=COLL_DINO, score=h["score"],
                           rank=i + 1, meta=h.get("meta") or {}) for i, h in enumerate(raw_dino)]
    clip_hits = [RecallHit(element_id=h["id"], collection=COLL_CLIP, score=h["score"],
                           rank=i + 1, meta=h.get("meta") or {}) for i, h in enumerate(raw_clip)]
    # 比对次数如实上报（UI 显示"真查了"：示例 5 元素 × 4 库 = 20）
    return dino_hits, clip_hits, len(dino_hits) + len(clip_hits)


def keyword_recall(layer: ElementLayer, top_k: int = RECALL_TOP_K) -> List[Tuple[str, float]]:
    """词账支路：水印编号 / EXIF stock-id / 图库 ID 的精确匹配。"""
    kw = keyword_store()
    query = " ".join(x for x in (layer.watermark_no, layer.brand, layer.source_domain) if x)
    return kw.search(query, top_k) if query else []


# =========================================================================
# ② RRF 融合
# =========================================================================
def fuse_ranks(dino_hits: List[RecallHit], clip_hits: List[RecallHit],
               kw_hits: Optional[List[Tuple[str, float]]] = None) -> List[Tuple[str, float]]:
    """RRF(k=60)，三路（词账 + 双塔）。"""
    rankings = [[h.element_id for h in dino_hits], [h.element_id for h in clip_hits]]
    if kw_hits:
        rankings.append([doc_id for doc_id, _ in kw_hits])
    return rrf_fuse(rankings, k=RRF_K)


# =========================================================================
# ③ 几何校验 + ④ 域名归类 + ⑤ 融合打分
# =========================================================================
def verify_geometry(query_layer: ElementLayer, candidate_layer: Optional[ElementLayer],
                    candidate_ref: str) -> GeoCheck:
    matcher = get_matcher()
    cand_ref = (candidate_layer.rgba_key if candidate_layer else candidate_ref) or candidate_ref
    res = matcher.match(query_layer.rgba_key or query_layer.element_id, cand_ref,
                        crop_ratio_a=query_layer.crop_ratio,
                        crop_ratio_b=candidate_layer.crop_ratio if candidate_layer else 1.0)
    return GeoCheck(inlier_ratio=float(res["inlier_ratio"]), matches=int(res["matches"]),
                    backend=str(res.get("backend", "stub")))


def fusion_score(sim: float, geo: GeoCheck, meta_bonus: bool = False, watermark_hit: str = "") -> float:
    """最终分 = 检索相似度 × 几何一致率 + 元数据加分 + 水印加分（§6 原式）。"""
    score = sim * max(0.0, geo.inlier_ratio)
    if meta_bonus:
        score += METADATA_BONUS
    if watermark_hit:
        score += WATERMARK_BONUS
    return round(min(1.0, score), 6)


def classify_risk(score: float, geo: GeoCheck, category: str = "") -> RiskLevel:
    """三级判定 + 灰色带识别。几何不达标直接压到 low（构图相似 ≠ 同一张被裁过）。"""
    if geo.inlier_ratio < GEO_INLIER_MIN or geo.matches < GEO_MATCH_MIN:
        return "low"
    if GRAY_BAND_LOW <= score <= GRAY_BAND_HIGH:
        return "mid"          # 灰色带 → 交 Agent
    return "high" if score >= RISK_HIGH_TH else ("mid" if score >= RISK_MID_TH else "low")


def is_gray_band(score: float) -> bool:
    return GRAY_BAND_LOW <= score <= GRAY_BAND_HIGH


# =========================================================================
# 编排：一个元素的完整检索
# =========================================================================
def retrieve_element(layer: ElementLayer, seed_pool: Optional[Dict[str, ElementLayer]] = None,
                     enable_agent: bool = True, agent_budget_rounds: Optional[int] = None) -> RetrievalResult:
    seed_pool = seed_pool or {}
    dino_hits, clip_hits, n_dino_clip = dual_recall(layer)
    kw_hits = keyword_recall(layer)
    fused = fuse_ranks(dino_hits, clip_hits, kw_hits)
    by_id = {h.element_id: h for h in (dino_hits + clip_hits)}
    kw_ids = {d for d, _ in kw_hits}

    compare_count = n_dino_clip + len(kw_hits)
    evidences: List[Evidence] = []
    for cand_id, rrf_score in fused:
        hit = by_id.get(cand_id)
        # 词账命中的候选**可能不在双塔 top-K 里**（by_id 查不到 hit）——
        # 这正是词账支路的价值（水印编号精确匹配，向量召不出来）。
        # 此时候选元数据退化为空 dict，后面的 source_url/domain 都走兜底分支。
        cand_layer = seed_pool.get(cand_id) or (hit.meta if hit else {}) or {}
        sim = _normalize_sim(rrf_score, fused)
        geo = verify_geometry(layer, _as_layer(cand_id, cand_layer), cand_id)
        dom = classify_domain(str(cand_layer.get("source_url", "") if isinstance(cand_layer, dict) else ""))
        watermark_hit = _watermark_hit(layer, cand_id, kw_ids)
        meta_bonus = bool(kw_ids & {cand_id, f"domain:{cand_id}", f"brand:{cand_id}"}) or \
            bool(isinstance(cand_layer, dict) and cand_layer.get("is_copyright_stock"))
        final = fusion_score(sim, geo, meta_bonus, watermark_hit)
        risk = classify_risk(final, geo, layer.category)
        evidences.append(Evidence(
            evidence_id=generate_id("ev_"), element_id=layer.element_id,
            source_url=str(cand_layer.get("source_url", "") if isinstance(cand_layer, dict) else "") or f"seed://{cand_id}",
            domain=str(dom["domain"]) or str(cand_layer.get("source_domain", "") if isinstance(cand_layer, dict) else ""),
            domain_type=dom["domain_type"],
            sim_global=round(sim, 6), geo_inlier_ratio=geo.inlier_ratio, feat_matches=geo.matches,
            watermark_hit=watermark_hit, exif_hit=str(cand_layer.get("exif_stock_id", "") if isinstance(cand_layer, dict) else ""),
            final_score=final, risk_level=risk,
            rationale=llm_gateway().rationale(layer.category, sim, geo.inlier_ratio, geo.matches,
                                              dom["domain_type"], watermark_hit),
            trace={"rrf": round(rrf_score, 6),
                   # 这个候选是在哪几路被召回的（如实举证"从哪个库查到的"）
                   "collections": sorted({h.collection for h in _hit_routes_of(cand_id, dino_hits, clip_hits)}),
                   "keyword_hit": cand_id in kw_ids,
                   # 冗余进 trace：CSV 导出以 trace 为唯一来源（§5.4 每列可落 CSV），
                   # 契约字段 candidate_thumbnail_key 仍保留给 UI 直接用。
                   "candidate_thumbnail_key": f"seed://{cand_id}/thumb.png"},
            candidate_thumbnail_key=f"seed://{cand_id}/thumb.png",
        ))
        compare_count += 1     # 每个候选一次几何校验

    evidences.sort(key=lambda e: e.final_score, reverse=True)
    best = evidences[0] if evidences else None
    gray = bool(best and is_gray_band(best.final_score))

    result = RetrievalResult(
        element_id=layer.element_id, hits=evidences, compare_count=compare_count,
        in_gray_band=gray,
    )
    # 灰色带 → 交 Agent 换查法（≤3 轮 / ≤15s / 全留痕；禁用时降级转人工）
    if gray and enable_agent:
        from app.agent.orchestrator import run_agent_for_element

        result = run_agent_for_element(layer, result, seed_pool=seed_pool,
                                       max_rounds=agent_budget_rounds)
    return result


def retrieve_batch(layers: List[ElementLayer], seed_pool: Optional[Dict[str, ElementLayer]] = None,
                   enable_agent: bool = True) -> List[RetrievalResult]:
    return [retrieve_element(l, seed_pool, enable_agent) for l in layers]


# ---------------------------------------------------------------------------
def _query_vector(layer: ElementLayer, which: str) -> List[float]:
    """查询向量：优先复用入库时的指纹（同一元素自查必然 top1，便于冒烟验证链路通不通）。"""
    from core.models.base import pseudo_vector
    from config import VECTOR_DIM

    if which == "dino":
        if layer.dino_fingerprint:
            return pseudo_vector(layer.dino_fingerprint, VECTOR_DIM)
        return get_embedder_dino().embed_image(layer.rgba_key or layer.element_id,
                                               (layer.bbox.x, layer.bbox.y, layer.bbox.w, layer.bbox.h))
    if layer.clip_fingerprint:
        return pseudo_vector(layer.clip_fingerprint, VECTOR_DIM)
    return get_embedder_clip().embed_image(layer.rgba_key or layer.element_id,
                                           caption=layer.description or layer.ocr_text)


def _normalize_sim(rrf_score: float, fused: List[Tuple[str, float]]) -> float:
    """RRF 分是相对量 → 用同批最大值归一到 [0,1] 当作"检索相似度"。"""
    top = max((s for _, s in fused), default=0.0)
    return (rrf_score / top) if top > 0 else 0.0


def _as_layer(cand_id: str, meta) -> Optional[ElementLayer]:
    if isinstance(meta, ElementLayer):
        return meta
    return None


def _hit_routes_of(cand_id: str, dino_hits: List[RecallHit],
                   clip_hits: List[RecallHit]) -> List[RecallHit]:
    """候选来自哪几路召回（同一候选常被双路同时命中 → 这就是 RRF 排名靠前的原因）。"""
    return [h for h in (dino_hits + clip_hits) if h.element_id == cand_id]


def _watermark_hit(layer: ElementLayer, cand_id: str, kw_ids: set) -> str:
    if not layer.watermark_no:
        return ""
    return layer.watermark_no if f"wm:{cand_id}" in kw_ids or cand_id in kw_ids else ""
