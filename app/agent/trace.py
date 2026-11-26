"""Agent 过程留痕 → agent_trace 表（护栏第 4 条）。

留痕不是日志打印，而是**可回放的数据**：工具序列 + 中间候选图 + 判定语 + 耗时，
全部随证据一起导出 CSV（`app/risk/exporter.py`），答辩时可逐轮回放。
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from database import NoFilterSession
from model import AgentTrace
from utils import generate_id

logger = logging.getLogger(__name__)


def write_trace(record: Dict[str, Any]) -> str:
    trace_id = generate_id("t_")
    s = NoFilterSession()
    try:
        s.add(AgentTrace(
            trace_id=trace_id, run_id=record.get("run_id", ""),
            element_id=record.get("element_id", ""), round=int(record.get("round", 1)),
            tool=record.get("tool", ""), input=record.get("input") or {},
            observed=record.get("observed") or {}, judgement=record.get("judgement", ""),
            cost_ms=int(record.get("cost_ms", 0)), engine=record.get("engine", "langgraph"),
        ))
        s.commit()
    except Exception as exc:
        s.rollback()
        logger.warning("agent_trace 写入失败（留痕不能反噬主链路）：%s", exc)
    finally:
        s.close()
    return trace_id


def replay(element_id: str, run_id: Optional[str] = None) -> List[Dict[str, Any]]:
    """按元素回放工具序列（答辩/复盘用）。"""
    from sqlalchemy import select

    s = NoFilterSession()
    try:
        stmt = select(AgentTrace).where(AgentTrace.element_id == element_id).order_by(AgentTrace.created_at)
        if run_id:
            stmt = stmt.where(AgentTrace.run_id == run_id)
        return [
            {"round": r.round, "tool": r.tool, "input": r.input, "observed": r.observed,
             "judgement": r.judgement, "cost_ms": r.cost_ms, "engine": r.engine}
            for r in s.scalars(stmt).all()
        ]
    finally:
        s.close()
