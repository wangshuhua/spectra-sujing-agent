# -*- coding: utf-8 -*-
"""api.agent.schemas —— Agent 工具/引擎的 HTTP 契约。"""
from typing import Any, Dict, List

from pydantic import BaseModel, Field


class ToolCallRequest(BaseModel):
    """工具直调：只给 element_id + 工具入参（工具本身从库里取元素图层）。"""

    element_id: str
    round: int = Field(default=1, ge=1, le=3, description="第几轮（护栏上限 3）")
    engine: str = Field(default="hermes", description="留痕用引擎标记：hermes|langgraph|manual")
    run_id: str = ""
    params: Dict[str, Any] = Field(default_factory=dict)


class TaskSubmitRequest(BaseModel):
    """灰色带整元素委托（对应 HermesTaskClient.submit_task 的上行契约）。"""

    element_id: str
    instruction: str = Field(default="", description="缺省时由编排层生成灰色带处置指令")
    max_rounds: int = Field(default=0, ge=0, le=3, description="0 = 用配置默认")
    engine: str = Field(default="", description="空 = 走 resolve_engine() 三级运行时")


class TaskQueryRequest(BaseModel):
    task_id: str
