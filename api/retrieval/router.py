# -*- coding: utf-8 -*-
"""api.retrieval.router —— L3 检索：再查一遍 / 查证据 / 回放 Agent 过程。

接口
----
  S.1 POST /retrieval/search                已入库元素重查（可开 Agent）
  S.2 POST /retrieval/search/dry-run        临时框选即席检索（**不写库**）
  S.3 GET  /retrieval/evidence              ?element_id= 或 ?batch_id=（DB 里的历史证据）
  S.4 GET  /retrieval/trace/{element_id}    Agent 工具序列回放（含护栏配置）
  S.5 GET  /retrieval/params                当前混合检索超参（答辩"参数怎么定的"）

真实感要点
----------
S.1 每次重查都**回写 evidence**（新 evidence_id），所以复核台点一次"重新检索"
在库里留一次痕；S.2 明确 dry_run=true 且**不落库**，两条路不会互相污染。
"""
import logging
from typing import Any, Dict, List

from fastapi import APIRouter, Query
from sqlalchemy import select

from api.envelope import fail_response, ok_response, require
from api.retrieval.schemas import SearchByBBoxRequest, SearchRequest
from config import (AGENT_MAX_ROUNDS_PER_ELEMENT, AGENT_MAX_SECONDS_PER_IMAGE,
                    AGENT_TIMEOUT_ACTION, GEO_INLIER_MIN, GEO_MATCH_MIN,
                    GRAY_BAND_HIGH, GRAY_BAND_LOW, HNSW_EF, METADATA_BONUS,
                    RECALL_TOP_K, RISK_HIGH_TH, RISK_MID_TH, RRF_K,
                    VECTOR_BACKEND, WATERMARK_BONUS, resolve_engine)
from contexts import ctx_element_id
from core.contracts import ElementLayer, Evidence as EvidenceContract
from database import NoFilterSession
from model import Element, Evidence as EvidenceORM
from app.agent.trace import replay
from app.embed.service import embed_elements
from app.retrieval.library import load_reference_pool
from app.retrieval.service import retrieve_element
from app.risk.service import persist_evidences

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/retrieval", tags=["L3 检索与证据"])


def _layer_of(element_id: str) -> ElementLayer:
    s = NoFilterSession()
    try:
        e = s.get(Element, element_id)
        if e is None:
            raise ValueError(f"元素不存在：{element_id}")
        return ElementLayer(
            element_id=e.element_id, asset_id=e.asset_id, batch_id=e.batch_id,
            category=e.category, bbox=e.bbox or {}, source_path=e.source_path, conf=e.conf,
            crop_ratio=e.crop_ratio, mask_key=e.mask_key, rgba_key=e.rgba_key,
            dino_fingerprint=e.dino_fingerprint, clip_fingerprint=e.clip_fingerprint,
            brand=e.brand, source_domain=e.source_domain,
            is_copyright_stock=e.is_copyright_stock, license_status=e.license_status,
        )
    finally:
        s.close()


@router.post("/search", summary="对已入库元素重新检索（灰色带可交 Agent）")
async def search(req: SearchRequest):
    ctx_element_id.set(req.element_id)
    try:
        layer = _layer_of(req.element_id)
    except ValueError as exc:
        return fail_response(str(exc), stage="search")
    # ★ 必须显式带底库候选池。retrieve_element 的 seed_pool 缺省是 {}，
    #   而 reference_recall 在池为空时**直接返回 ([], [])** —— 于是"底库参照分路"
    #   整条静默失效：检索照样出 27 条 hits、照样落证据、接口全程 200，
    #   但 is_reference 恒 False。后果分两头都坏：
    #     · UI：命中列表按 is_reference 分栏，"底库命中"那一栏永远空着，
    #       看起来就是"品牌参照举证没做出来"；
    #     · 验证脚本：它读的是 pipeline 落库的证据行（那条路有池，refs=99），
    #       于是"脚本 11/11 PASS"和"界面底库栏全空"能同时成立。
    #   pipeline 与 agent tools 早就各自调了 load_reference_pool，唯独这个
    #   被界面直接点的接口漏了。
    try:
        result = retrieve_element(layer, seed_pool=load_reference_pool(),
                                  enable_agent=req.enable_agent)
        persist_evidences([result])      # 重查留痕：新 evidence_id，不覆盖历史
    except Exception as exc:      # noqa: BLE001
        logger.exception("检索失败 element_id=%s", req.element_id)
        return fail_response(f"检索失败：{exc}", stage="search")
    return ok_response({
        "element_id": result.element_id, "compare_count": result.compare_count,
        "in_gray_band": result.in_gray_band, "agent_used": result.agent_used,
        "agent_engine": result.agent_engine, "escalated_to_human": result.escalated_to_human,
        "hits": [h.model_dump() for h in result.hits], "dry_run": False,
    })


@router.post("/search/dry-run", summary="临时框选即席检索（不写库）")
async def search_dry_run(req: SearchByBBoxRequest):
    if req.category not in ElementLayer.categories():
        return require(False, f"category 必须在闭集内：{ElementLayer.categories()}")
    # 临时 element_id 带 tmp_ 前缀：万一上游误当正式元素处理，一眼能看出来
    layer = ElementLayer(element_id=f"tmp_{req.asset_id}", asset_id=req.asset_id,
                         category=req.category, bbox=req.bbox, source_path="text",
                         conf=1.0, crop_ratio=round(req.bbox.area, 4))
    try:
        embed_elements([layer])          # 只为算查询向量；写进 mock 不写 DB
        result = retrieve_element(layer, seed_pool=load_reference_pool(),
                                  enable_agent=req.enable_agent)
    except Exception as exc:      # noqa: BLE001
        logger.exception("即席检索失败 asset_id=%s", req.asset_id)
        return fail_response(f"即席检索失败：{exc}", stage="search")
    return ok_response({
        "element_id": result.element_id, "compare_count": result.compare_count,
        "in_gray_band": result.in_gray_band, "agent_used": result.agent_used,
        "agent_engine": result.agent_engine, "escalated_to_human": result.escalated_to_human,
        "hits": [h.model_dump() for h in result.hits], "dry_run": True,
        "note": "本次未写 evidence 表；确认无误后用 /decompose/elements/{id}/refix 正式改框",
    })


@router.get("/evidence", summary="历史证据查询（DB 权威）")
async def list_evidence(element_id: str = Query(default=""), batch_id: str = Query(default=""),
                        risk_level: str = Query(default=""), limit: int = Query(default=200, ge=1, le=2000)):
    if not element_id and not batch_id:
        return require(False, "element_id 与 batch_id 至少给一个（避免全表扫描）")
    s = NoFilterSession()
    try:
        rows = s.scalars(select(EvidenceORM).order_by(EvidenceORM.created_at.desc())
                         .limit(limit * 5)).all()
        if element_id:
            rows = [r for r in rows if r.element_id == element_id]
        if batch_id:
            ids = {e.element_id for e in s.scalars(select(Element).where(Element.batch_id == batch_id)).all()}
            rows = [r for r in rows if r.element_id in ids]
        if risk_level:
            rows = [r for r in rows if r.risk_level == risk_level]
        rows = rows[:limit]
        items: List[Dict[str, Any]] = [_evidence_dict(r) for r in rows]
        return ok_response({"element_id": element_id, "batch_id": batch_id,
                            "total": len(items), "items": items})
    finally:
        s.close()


def _evidence_dict(r) -> Dict[str, Any]:
    """ORM 行 → 与 CSV 列同序的 dict（列名来源仍是契约，避免两处各写一份）。"""
    out: Dict[str, Any] = {}
    for col in EvidenceContract.CSV_COLUMNS:
        out[col] = (r.trace or {}) if col == "trace" else getattr(r, col, None)
    return out


@router.get("/trace/{element_id}", summary="Agent 工具序列回放")
async def get_trace(element_id: str, run_id: str = Query(default="")):
    rounds = replay(element_id, run_id or None)
    return ok_response({
        "element_id": element_id, "rounds": rounds,
        "guardrails": {
            "max_rounds": AGENT_MAX_ROUNDS_PER_ELEMENT,
            "max_seconds_per_image": AGENT_MAX_SECONDS_PER_IMAGE,
            "on_timeout": AGENT_TIMEOUT_ACTION,
            "engine_resolved": resolve_engine(),
        },
    })


@router.get("/params", summary="当前混合检索超参（口径公开）")
async def get_params():
    from app.risk.service import thresholds_snapshot

    return ok_response({
        "recall_top_k": RECALL_TOP_K, "rrf_k": RRF_K,
        "gray_band": [GRAY_BAND_LOW, GRAY_BAND_HIGH],
        "geo_gate": {"inlier_ratio_min": GEO_INLIER_MIN, "feat_matches_min": GEO_MATCH_MIN},
        "bonus": {"metadata": METADATA_BONUS, "watermark": WATERMARK_BONUS},
        "score_formula": "final = sim × geo_inlier_ratio + metadata_bonus + watermark_bonus",
        "risk_thresholds": thresholds_snapshot(),
        "static_thresholds": {"high": RISK_HIGH_TH, "mid": RISK_MID_TH},
        "vector_backend": VECTOR_BACKEND, "hnsw_ef_search": HNSW_EF,
        "timing_note": "以上为当前生效值；耗时类指标均为 design_target（R10）",
    })
