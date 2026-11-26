# -*- coding: utf-8 -*-
"""api.review.schemas —— 复核改判（RL 唯一奖励源）的 HTTP 契约。"""
from typing import Dict, List

from pydantic import BaseModel, Field

ReviewAction = ["confirm", "false_positive", "missed"]


class ReviewRequest(BaseModel):
    element_id: str
    action: str = Field(description="confirm（维持）| false_positive（误报）| missed（漏报）")
    reviewer: str = Field(default="", description="操作人；留空取上下文 update_by")
    note: str = Field(default="", description="改判理由；会进图谱 Judgment 节点 rationale")
    write_graph: bool = Field(default=True, description="是否把改判回写为判例（Judgment 节点）")
    absorb_rl: bool = Field(default=True, description="是否立即回流阈值/Bandit")


class ReviewBatchRequest(BaseModel):
    items: List[ReviewRequest] = Field(default_factory=list)


class ReviewOut(BaseModel):
    review_id: str
    element_id: str
    category: str
    action: str
    judgment_id: str = ""
    rl: Dict[str, int] = Field(default_factory=dict)
    threshold_after: float = 0.0
