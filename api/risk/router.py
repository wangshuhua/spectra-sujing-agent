# -*- coding: utf-8 -*-
"""api.risk.router —— L4 定级口径 + L5 导出下载。

接口
----
  R.1 GET /risk/asset/{asset_id}          素材级定级（组合推理结果 + 依据 + 免责声明）
  R.2 GET /risk/thresholds                当前生效阈值（含 RL 分桶后的类别阈值）
  R.3 GET /risk/queue                     待复核队列（manual + high，按分数倒序）
  R.4 POST /risk/export                   重新导出批次产物
  R.5 GET /risk/download                  ?batch_id=&kind=  产物下载（FileResponse）

口径纪律（不可松动）
------------------
* 任何返回给法务的判定文本都必须带 DISCLAIMER：**不构成法律意见**（R2）。
* `manual` 不是错误状态，是 Agent 预算耗尽/超时的**显式降级**，出现在队列里
  而不是被悄悄压成 low —— "不硬撑出结论"要能在数据上被验证。
"""
import logging
from typing import Dict, List

from fastapi import APIRouter, Query, Response
from fastapi.responses import FileResponse
from sqlalchemy import select

from api.envelope import fail_response, ok_response, require
from api.risk.schemas import ExportRequest
from config import MINIO_BUCKET_REPORTS
from core.storage import minio_gateway
from database import NoFilterSession
from core.contracts import DOMAIN_TYPES, Evidence, RetrievalResult
from model import Asset, Element, Evidence as EvidenceORM
from app.agent.trace import replay
from app.risk.exporter import (export_agent_trace_csv, export_evidence_csv,
                               export_report, exported_keys)
from app.risk.service import (DISCLAIMER, combine_asset, grade_element,
                              thresholds_snapshot)

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/risk", tags=["L4 定级 / L5 导出"])

_EXPORT_FN = {
    "evidence_csv": export_evidence_csv,
    "agent_trace_csv": export_agent_trace_csv,
}

# manual 的判定口径：Agent 预算耗尽/超时 → 转人工。当前实现把这条信息写在
# evidence.trace["escalated"] 与 agent_trace 里，而不是 evidence.risk_level
# （risk_level 存的是**证据本身**的级别，改判级别会让人误以为证据升级了）。
# 队列取的是"几何达标但被 Agent 放弃定论"的那批，与 manual 语义等价。
_QUEUE_LEVELS = ("high", "mid")


@router.get("/asset/{asset_id}", summary="素材级定级（组合推理 + 依据）")
async def asset_risk(asset_id: str):
    s = NoFilterSession()
    try:
        a = s.get(Asset, asset_id)
        if a is None:
            return require(False, f"素材不存在：{asset_id}")
        elements = s.scalars(select(Element).where(Element.asset_id == asset_id)).all()
        element_ids = [e.element_id for e in elements]
        rows = []
        if element_ids:
            rows = s.scalars(select(EvidenceORM).where(EvidenceORM.element_id.in_(element_ids))).all()
    finally:
        s.close()

    results = _group_results(element_ids, rows)
    verdict = combine_asset(results)
    # ★ 按 element_id 索引取**单个** RetrievalResult 去定级：
    #   原先写的是 grade_element(_group_results([e.element_id], rows)) ——
    #   传进去的是 **list**，而 grade_element 读的是 res.hits（单个对象）
    #   → AttributeError: 'list' object has no attribute 'hits' → 整个接口 500。
    #   只要该素材有元素就会炸（153 实测：智能体按 skill 调 /risk/asset/{id} 必现）。
    #   顺带：原来每个元素都把全量 rows 重新分组一遍（N+1 次遍历），这里查一次表。
    level_by_element = {r.element_id: grade_element(r) for r in results}
    return ok_response({
        "asset_id": asset_id, "filename": a.filename, "risk_level_saved": a.risk_level,
        "risk_level_recomputed": verdict["risk_level"], "rationale": verdict["rationale"],
        "element_levels": verdict["element_levels"], "compare_total": verdict["compare_total"],
        "elements": [{"element_id": e.element_id, "category": e.category,
                      "level": level_by_element.get(e.element_id, "low"),
                      "is_manual_fixed": e.is_manual_fixed} for e in elements],
        "disclaimer": DISCLAIMER,
    })


# DB 的 domain_type 是裸 String(32)，而契约 Evidence 收的是 Literal 枚举。
# 历史行/外部写库一旦落进 "stock"、"copyright" 这类近义值，pydantic 会直接
# ValidationError → 整个 /risk/asset 接口 500（和 grade_element 传 list 那类
# 故障同源：接口把"下游函数很挑"这件事当成不会发生）。这里兜底成 other，
# 但**必须留 warning** —— 静默兜底会把数据脏掉这件事一起藏起来。
_DOMAIN_FALLBACK = "other"


def _safe_domain_type(value: str, *, evidence_id: str = "") -> str:
    if value in DOMAIN_TYPES:
        return value
    logger.warning(
        "证据 domain_type 取值不在枚举内，按 %r 兜底：evidence_id=%s value=%r",
        _DOMAIN_FALLBACK, evidence_id, value)
    return _DOMAIN_FALLBACK


def _group_results(element_ids: List[str], rows) -> List[RetrievalResult]:
    """DB 证据行 → 契约对象（复用 combine_asset / grade_element 的同一套判定逻辑）。"""
    by_el: Dict[str, List[Evidence]] = {eid: [] for eid in element_ids}
    for r in rows:
        if r.element_id not in by_el:
            continue
        by_el[r.element_id].append(Evidence(
            evidence_id=r.evidence_id, element_id=r.element_id, source_url=r.source_url,
            domain=r.domain,
            domain_type=_safe_domain_type(r.domain_type, evidence_id=r.evidence_id),
            sim_global=r.sim_global,
            geo_inlier_ratio=r.geo_inlier_ratio, feat_matches=r.feat_matches,
            watermark_hit=r.watermark_hit, exif_hit=r.exif_hit, final_score=r.final_score,
            risk_level=r.risk_level, rationale=r.rationale, trace=r.trace or {},
        ))
    out = []
    for eid, evs in by_el.items():
        res = RetrievalResult(element_id=eid, hits=evs, compare_count=len(evs))
        res.escalated_to_human = any(bool((e.trace or {}).get("escalated")) for e in evs)
        out.append(res)
    return out


@router.get("/thresholds", summary="当前生效阈值（含 RL 分桶）")
async def thresholds():
    snap = thresholds_snapshot()
    return ok_response({**snap, "note": "冷启动统一 0.85 偏保守；review 回流后由 "
                                        "app.rl.bandit.ThresholdLearner 按类别分桶在线更新（§7）"})


@router.get("/queue", summary="待复核队列（manual + high）")
async def review_queue(batch_id: str = Query(default=""), limit: int = Query(default=50, ge=1, le=500)):
    s = NoFilterSession()
    try:
        stmt = select(EvidenceORM).order_by(EvidenceORM.final_score.desc()).limit(limit * 6)
        rows = s.scalars(stmt).all()
        rows = [r for r in rows if r.risk_level in _QUEUE_LEVELS]
        if batch_id:
            ids = {e.element_id for e in s.scalars(select(Element).where(Element.batch_id == batch_id)).all()}
            rows = [r for r in rows if r.element_id in ids]
        items: List[Dict[str, object]] = []
        for r in rows[:limit]:
            e = s.get(Element, r.element_id)
            items.append({
                "element_id": r.element_id, "evidence_id": r.evidence_id,
                "asset_id": e.asset_id if e else "", "category": e.category if e else "",
                "bbox": e.bbox if e else {}, "rgba_key": e.rgba_key if e else "",
                "final_score": r.final_score, "risk_level": r.risk_level,
                "source_url": r.source_url, "domain_type": r.domain_type,
                "geo_inlier_ratio": r.geo_inlier_ratio, "feat_matches": r.feat_matches,
                "watermark_hit": r.watermark_hit,
                "agent_rounds": len(replay(r.element_id)),
                "escalated_to_human": bool((r.trace or {}).get("escalated")),
                "rationale": r.rationale,
            })
        return ok_response({
            "batch_id": batch_id, "total": len(items), "items": items,
            "filter": {"risk_level_in": list(_QUEUE_LEVELS),
                       "escalated_to_human": "trace.escalated=true（见队列项同名字段）"},
            "disclaimer": DISCLAIMER,
        })
    finally:
        s.close()


@router.post("/export", summary="重新导出批次产物")
async def export(req: ExportRequest):
    produced: Dict[str, str] = {}
    try:
        for kind in req.kinds:
            if kind in _EXPORT_FN:
                produced.update(_EXPORT_FN[kind](req.batch_id))
            elif kind == "report_json":
                produced.update(export_report(req.batch_id, {"batch_id": req.batch_id,
                                                             "regenerated": True}))
            else:
                return require(False, f"未知产物类型 {kind}，可选：{list(_EXPORT_FN) + ['report_json']}")
    except Exception as exc:      # noqa: BLE001
        return fail_response(f"导出失败：{exc}", stage="export")
    return ok_response({"batch_id": req.batch_id, "exports": produced})


@router.get("/download", summary="产物下载（csv/json 直接回文件）")
async def download(batch_id: str = Query(...), kind: str = Query(default="evidence_csv")):
    keys = exported_keys(batch_id)
    key = keys.get(kind)
    if not key:
        return require(False, f"没有 {kind} 的导出登记（本进程内）。先 POST /risk/export 重新导出")
    store = minio_gateway()
    payload = store.get_bytes(MINIO_BUCKET_REPORTS, key)
    if payload is None:
        return require(False, f"产物不存在：{MINIO_BUCKET_REPORTS}/{key}")
    local = store.local_path(MINIO_BUCKET_REPORTS, key)
    media = "text/csv" if kind.endswith("csv") else "application/json"
    if local:
        return FileResponse(local, media_type=media, filename=f"{batch_id}_{kind}")
    return Response(content=payload, media_type=media,
                    headers={"Content-Disposition": f'attachment; filename="{batch_id}_{kind}"'})
