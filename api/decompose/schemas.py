# -*- coding: utf-8 -*-
"""api.decompose.schemas —— L2 分解/人工修正的 HTTP 契约。

★ 只在这里定义"传什么"，元素本身的结构仍是 core.contracts.ElementLayer。
"""
from typing import List, Optional

from pydantic import BaseModel, Field

from core.contracts import ElementLayer


class BBoxIn(BaseModel):
    x: float = Field(ge=0, description="左上角 x（原图像素坐标）")
    y: float = Field(ge=0)
    w: float = Field(gt=0, description="宽度（必须 >0，避免零面积元素污染向量账）")
    h: float = Field(gt=0)


class RefixRequest(BaseModel):
    """人工框选修正：只重算**这一个**元素，不整图重跑（§8）。"""

    bbox: BBoxIn
    category: str = Field(description="闭集：背景图|人物|商品|标识|水印文字")
    reviewer: str = Field(default="", description="操作人；留空取上下文 update_by")


class RefixResponse(BaseModel):
    element_id: str
    recomputed: bool
    risk_level: str
    compare_count: int


class ElementOut(ElementLayer):
    """直接复用层间契约输出（少一层映射 = 少一处会漂移的地方）。"""


class ElementListOut(BaseModel):
    asset_id: str = ""
    batch_id: str = ""
    total: int = 0
    items: List[ElementOut] = Field(default_factory=list)
