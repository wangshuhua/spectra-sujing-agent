# -*- coding: utf-8 -*-
"""api.envelope —— 全站统一响应外壳（对齐现网 secai_hr_manager_agent 口径）。

契约
----
    成功: {"isSuccess": true,  "data": <任意结构>, "errorMessage": ""}
    失败: {"isSuccess": false, "data": null,       "errorMessage": "…（stage=…）：…"}

为什么失败必须显式回 isSuccess=false（而不是空数据 / HTTP 200 + 空列表）
--------------------------------------------------------------------
本服务输出直接进**复核工作台和证据 CSV**：把"没查到"和"查失败"混为一谈，
表现是"这批图风险很低"，错在下游且极难回溯。所以：

  - 依赖不可用、落库异常、Agent 超时 → 一律 isSuccess=false 并带 stage；
  - 只有"确实查完且无命中"才回 data 为空列表 + `reason` 说明。

stage 命名约定（与日志一致，便于运维一眼定位）：
    guard（入参/前置校验）、ingest、decompose、embed、search、agent、
    graph、risk、export、review、rl、hermes
"""
from typing import Any, Optional

import logging


def ok_response(data: Any) -> dict:
    return {"isSuccess": True, "data": data, "errorMessage": ""}


def fail_response(message: str, stage: str = "", **extra) -> dict:
    text = message if not stage else f"未完成（stage={stage}）：{message}"
    body = {"isSuccess": False, "data": None, "errorMessage": text}
    body.update({k: v for k, v in extra.items() if v is not None})
    return body


def fail_and_log(logger, exc: Exception, stage: str, action: str = "接口调用") -> dict:
    logger.exception("%s失败（stage=%s）：%s", action, stage, exc)
    return fail_response(f"{action}失败：{exc}", stage=stage)


def require(condition: bool, message: str) -> Optional[dict]:
    """入参校验小工具：不合法时返回可直接 return 的失败外壳。"""
    return None if condition else fail_response(message, stage="guard")
