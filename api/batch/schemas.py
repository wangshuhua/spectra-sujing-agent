# -*- coding: utf-8 -*-
"""api.batch.schemas —— 批次接口出入参模型（HTTP 层，不改层间契约）。"""
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class BatchRunRequest(BaseModel):
    """JSON 方式提交：`zip_base64` 或 `zip_path` 二选一（便于脚本/CI 调用）。

    ZIP 上传走 multipart（见 router 的 `/batch/upload`），这里给的是无文件句柄的通道。
    """

    name: str = Field(default="未命名批次", description="批次名（会写进 batch.name）")
    zip_base64: str = Field(default="", description="ZIP 的 base64（与 zip_path 二选一）")
    zip_path: str = Field(default="", description="服务端可读的 ZIP 绝对路径")
    enable_agent: bool = Field(default=True, description="灰色带是否交给 Agent（关掉=纯机械判定）")
    use_queue: bool = Field(default=False, description="True 走 build_queue 抢占式；False 本进程顺序跑")
    seed_pool_path: str = Field(default="", description="可选：种子池 JSON（logo 底库预热）")
    async_mode: bool = Field(default=False, description="True 立即回 batch_id，后台线程跑")


class BatchRunResponse(BaseModel):
    batch_id: str
    state: str = Field(description="done | running（async_mode=true 时为 running）")
    summary: Optional[Dict[str, Any]] = None


class BatchDetailResponse(BaseModel):
    batch_id: str
    name: str = ""
    state: str = ""
    asset_total: int = 0
    uploaded_at: str = ""
    mock_mode: Dict[str, bool] = Field(default_factory=dict)
    assets: List[Dict[str, Any]] = Field(default_factory=list)
