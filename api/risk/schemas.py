# -*- coding: utf-8 -*-
"""api.risk.schemas —— L4 定级 / L5 导出的 HTTP 契约。"""
from typing import Any, Dict, List

from pydantic import BaseModel, Field


class RiskItem(BaseModel):
    target_id: str = Field(description="asset_id 或 element_id")
    level: str = Field(description="high | mid | low | manual")
    rationale: str = ""
    disclaimer: str = ""


class ExportRequest(BaseModel):
    batch_id: str
    kinds: List[str] = Field(default_factory=lambda: ["evidence_csv", "agent_trace_csv", "report_json"],
                             description="要重新导出哪些产物")


class ThresholdsOut(BaseModel):
    global_high: float
    global_mid: float
    by_category: Dict[str, float] = Field(default_factory=dict)
    note: str = ""
