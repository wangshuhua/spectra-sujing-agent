"""请求/任务上下文（contextvars）。

`ctx_app_id` 等沿用参考工程命名；新增素镜专属的 batch/element/run 三件，
用于日志前缀与 agent_trace 留痕（§5.4 agent_trace 表）。
"""
from __future__ import annotations

import contextvars

# 沿用参考工程
ctx_app_id: contextvars.ContextVar[str] = contextvars.ContextVar("app_id", default="")
ctx_module_id: contextvars.ContextVar[str] = contextvars.ContextVar("module_id", default="")
ctx_update_by: contextvars.ContextVar[str] = contextvars.ContextVar("update_by", default="")

# 素镜专属
ctx_batch_id: contextvars.ContextVar[str] = contextvars.ContextVar("batch_id", default="")
ctx_element_id: contextvars.ContextVar[str] = contextvars.ContextVar("element_id", default="")
ctx_run_id: contextvars.ContextVar[str] = contextvars.ContextVar("run_id", default="")
