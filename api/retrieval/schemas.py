# -*- coding: utf-8 -*-
"""api.retrieval.schemas —— L3 检索与证据的 HTTP 契约。"""
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

from core.contracts import BBox, Evidence, GeoCheck


class SearchRequest(BaseModel):
    """对**已入库元素**再查一遍（复核台"重新检索"按钮 / Agent 手动换查法）。"""

    element_id: str
    enable_agent: bool = Field(default=True, description="命中灰色带时是否交 Agent")
    top_k: int = Field(default=0, ge=0, le=200, description="0 = 用配置默认 RECALL_TOP_K")
    category_filter: str = Field(default="", description="可选：只在某类元素里查（标量过滤）")


class SearchByBBoxRequest(BaseModel):
    """尚未入库的临时框选：给 asset_id + bbox，现场裁→现场查（不写库）。

    复核时最常见的动作是"这个框不对，我手动框一下看看"。走完整入库会把
    临时试探污染向量账，所以这里只算不写（dry-run）。
    """

    asset_id: str
    bbox: BBox
    category: str = Field(default="商品")
    enable_agent: bool = False


class SearchResponse(BaseModel):
    element_id: str
    compare_count: int
    in_gray_band: bool
    agent_used: bool = False
    agent_engine: str = ""
    escalated_to_human: bool = False
    hits: List[Evidence] = Field(default_factory=list)
    dry_run: bool = False


class EvidenceListOut(BaseModel):
    element_id: str = ""
    batch_id: str = ""
    total: int = 0
    items: List[Dict[str, Any]] = Field(default_factory=list)


class TraceOut(BaseModel):
    element_id: str
    rounds: List[Dict[str, Any]] = Field(default_factory=list)
    guardrails: Dict[str, Any] = Field(default_factory=dict)
