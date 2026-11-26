"""L5 导出：CSV 证据链 + 报告页（§8 最后一步 / §5.4 evidence 每列可落 CSV）。

产出三类产物，全部入 MinIO `sj-reports`：
  1. `evidence.csv`    —— 逐证据一行（15 字段，含 Agent 工具序列 JSON，可逐轮回放）
  2. `agent_trace.csv` —— Agent 过程留痕（护栏第 4 条：过程全留痕）
  3. `report.json`     —— 批次汇总（供报告页/前端渲染）

★ 所有耗时字段标 `design_target`（设计目标值）——实测以压测报告为准（R10 纪律）。
"""
from __future__ import annotations

import csv
import io
import json
import logging
from typing import Dict, List, Optional

from sqlalchemy import select

from config import MINIO_BUCKET_REPORTS
from core.contracts import Evidence
from core.storage import minio_gateway
from database import NoFilterSession
from model import AgentTrace, Asset, Batch, Evidence as EvidenceORM
from utils import generate_id

logger = logging.getLogger(__name__)


def export_evidence_csv(batch_id: str) -> Dict[str, str]:
    """导出整批证据链 CSV。列顺序 = Evidence.CSV_COLUMNS（与 DB 列一一对应）。

    返回值只放 `{产物类型: MinIO key}` —— 行数之类的统计走 `export_stats()`，
    不与产物混在同一个字典里。混用的后果很实在：
    `/batch/{id}/exports` 会把 `rows` 当成一个可下载产物列出来（点开是 404）。
    """
    s = NoFilterSession()
    try:
        assets = s.scalars(select(Asset).where(Asset.batch_id == batch_id)).all()
        asset_ids = {a.asset_id for a in assets}
        rows = s.scalars(select(EvidenceORM)).all()
        rows = [r for r in rows if _element_of_assets(r.element_id, asset_ids, s)]
        payload = io.StringIO()
        writer = csv.writer(payload)
        writer.writerow(Evidence.CSV_COLUMNS)
        for r in rows:
            writer.writerow([
                r.evidence_id, r.element_id, r.source_url, r.domain, r.domain_type,
                f"{r.sim_global:.6f}", f"{r.geo_inlier_ratio:.4f}", r.feat_matches,
                r.watermark_hit, r.exif_hit, f"{r.final_score:.6f}", r.risk_level, r.rationale,
                (r.trace or {}).get("candidate_thumbnail_key", ""),
                json.dumps(r.trace or {}, ensure_ascii=False),
            ])
        content = payload.getvalue().encode("utf-8-sig")     # BOM：Excel 打开中文不乱码
    finally:
        s.close()
    key = minio_gateway().put_content(MINIO_BUCKET_REPORTS, content, _name(batch_id, "evidence.csv"), "text/csv")
    _remember(batch_id, "evidence_csv", key)
    logger.info("证据链 CSV 导出：%s（%d 行）", key, len(rows))
    _stats(batch_id, "evidence_rows", len(rows))
    return {"evidence_csv": key}


def export_agent_trace_csv(batch_id: str) -> Dict[str, str]:
    """导出 Agent 工具序列（工具名/输入/观测/判定/耗时/引擎）。"""
    s = NoFilterSession()
    try:
        traces = s.scalars(select(AgentTrace).order_by(AgentTrace.created_at)).all()
        payload = io.StringIO()
        writer = csv.writer(payload)
        writer.writerow(["trace_id", "run_id", "element_id", "round", "tool",
                         "input", "observed", "judgement", "cost_ms", "engine"])
        for t in traces:
            writer.writerow([t.trace_id, t.run_id, t.element_id, t.round, t.tool,
                             json.dumps(t.input or {}, ensure_ascii=False),
                             json.dumps(t.observed or {}, ensure_ascii=False),
                             t.judgement, t.cost_ms, t.engine])
        content = payload.getvalue().encode("utf-8-sig")
    finally:
        s.close()
    key = minio_gateway().put_content(MINIO_BUCKET_REPORTS, content, _name(batch_id, "agent_trace.csv"), "text/csv")
    _remember(batch_id, "agent_trace_csv", key)
    _stats(batch_id, "agent_trace_rows", len(traces))
    return {"agent_trace_csv": key}


def export_report(batch_id: str, summary: Dict[str, object]) -> Dict[str, str]:
    payload = {
        "batch_id": batch_id,
        "summary": summary,
        "timing_note": "耗时字段为设计目标值（design_target），实测以压测报告为准（R10）",
        "design_target": {"per_image_seconds": 15, "batch50_seconds": 180},
        "disclaimer": "本结果为技术证据检索输出，不构成法律意见。",
    }
    key = minio_gateway().put_content(
        MINIO_BUCKET_REPORTS,
        json.dumps(payload, ensure_ascii=False, indent=2, default=str).encode("utf-8"),
        _name(batch_id, "report.json"), "application/json")
    _remember(batch_id, "report_json", key)
    return {"report_json": key}


# ---------------------------------------------------------------- 产物命名与登记
# 为什么带 run_id：同批次会被反复重跑（人工修正后重算、阈值调参回归），
# 固定文件名 = 后一次覆盖前一次，法务拿到的 CSV 和系统里看到的对不上号。
# 每次导出的实际 key 记进 batch.exports，/batch/{id}/exports 按登记回链接，
# 而不是靠"猜文件名"（猜错就表现为 exists=false 的空结果，极易误判为"没查到"）。
def _name(batch_id: str, suffix: str) -> str:
    from contexts import ctx_run_id

    run_id = ctx_run_id.get() or "latest"
    return f"{batch_id}_{run_id}_{suffix}"


_EXPORT_KEYS: Dict[str, Dict[str, str]] = {}


def _remember(batch_id: str, kind: str, key: str) -> None:
    _EXPORT_KEYS.setdefault(batch_id, {})[kind] = key


def exported_keys(batch_id: str) -> Dict[str, str]:
    """本进程内该批次登记过的产物 key（供 /batch/{id}/exports 如实回链接）。"""
    return dict(_EXPORT_KEYS.get(batch_id, {}))


_EXPORT_STATS: Dict[str, Dict[str, int]] = {}


def _stats(batch_id: str, name: str, value: int) -> None:
    _EXPORT_STATS.setdefault(batch_id, {})[name] = value


def export_stats(batch_id: str) -> Dict[str, int]:
    """本次导出的行数统计（与产物 key 分开登记，见 export_evidence_csv 的说明）。"""
    return dict(_EXPORT_STATS.get(batch_id, {}))


def _element_of_assets(element_id: str, asset_ids: set, s) -> bool:
    from model import Element

    row = s.get(Element, element_id)
    return bool(row and row.asset_id in asset_ids)
