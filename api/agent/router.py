# -*- coding: utf-8 -*-
"""api.agent.router —— Agent 工具箱 + 引擎状态 + 后台任务契约。

接口
----
  A.1 GET  /agent/tools                     六个工具的 schema 闭集（Hermes skills 注册依据）
  A.2 POST /agent/tools/{name}              单个工具直调（Hermes profile 的 skill 端点即此）
  A.3 GET  /agent/skill-manifest            Hermes profile 注册清单（部署时直接喂）
  A.4 GET  /agent/engine                    三级运行时当前实际生效的引擎
  A.5 POST /agent/tasks                     整元素委托（本进程后台线程 + 内存任务表）
  A.6 POST /agent/tasks/query               查任务状态
  A.7 POST /agent/tasks/wait                阻塞等任务（有上限，绝不无限等）

★ 工具名是**闭集**：A.2 只接受 TOOL_NAMES 里的六个。多一个名字就多一条
  未审计的能力暴露面（且 Hermes 侧 skills 是按这份清单注册的）。
★ A.5/A.6/A.7 对上契约与 HermesTaskClient 的 submit_task/query_task/
  is_finished/wait_task 完全同构，切引擎时调用方代码不用改。
★ 本进程的"后台任务"是内存表 + 线程：服务重启即丢，因此 /tasks 查询
  查不到时明确回 `unknown`（不是 `failed`），交由上层决定是否重投。
"""
import logging
import threading
import time
from typing import Any, Dict, Optional

from fastapi import APIRouter, Body, Path, Query

from api.agent.schemas import TaskQueryRequest, TaskSubmitRequest, ToolCallRequest
from api.envelope import fail_response, ok_response, require
from config import (AGENT_BATCH_SLA_SECONDS, AGENT_MAX_ROUNDS_PER_ELEMENT,
                    AGENT_MAX_SECONDS_PER_IMAGE, AGENT_TIMEOUT_ACTION,
                    HERMES_PROFILE, hermes_enabled, resolve_engine)
from core.storage import minio_gateway
from app.agent import hermes_task_client as hermes
from app.agent.tools import TOOL_NAMES, TOOL_SCHEMAS, call_tool, hermes_skill_manifest
from app.retrieval.service import retrieve_element
from utils import generate_id, new_run_id

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/agent", tags=["Agent 工具箱与引擎"])

# task_id -> 状态（进程内；与 api.batch 的 _PROGRESS 同一套取舍，见 README §已知限制）
_TASKS: Dict[str, Dict[str, Any]] = {}
_LOCK = threading.Lock()


@router.get("/tools", summary="六个工具 schema（闭集）")
async def list_tools():
    return ok_response({"names": TOOL_NAMES, "schemas": TOOL_SCHEMAS,
                        "note": "工具只做取信息/变换图像，**不做定级**（§4.2 职责边界）"})


@router.post("/tools/{name}", summary="工具直调（Hermes skill 端点）")
async def tool_endpoint(name: str = Path(..., description="六个闭集工具名之一"),
                        req: ToolCallRequest = Body(...)):
    if name not in TOOL_NAMES:
        return require(False, f"未注册的工具 {name}；闭集：{TOOL_NAMES}")
    from api.retrieval.router import _layer_of

    try:
        layer = _layer_of(req.element_id)
    except ValueError as exc:
        return fail_response(str(exc), stage="agent")
    try:
        obs = call_tool(name, layer, engine=req.engine, run_id=req.run_id or new_run_id(),
                        round_no=req.round, **req.params)
    except TypeError as exc:
        # 工具签名不匹配 = 调用方按错的 schema 传参，必须显式报错而不是吞掉
        return fail_response(f"入参与 {name} 的 schema 不匹配：{exc}", stage="agent")
    except Exception as exc:      # noqa: BLE001
        logger.exception("工具执行失败 %s element_id=%s", name, req.element_id)
        return fail_response(f"工具执行失败：{exc}", stage="agent")
    return ok_response(obs)


@router.get("/skill-manifest", summary="Hermes profile skills 注册清单")
async def skill_manifest():
    return ok_response(hermes_skill_manifest())


@router.get("/engine", summary="三级运行时当前生效引擎")
async def engine_status():
    return ok_response({
        "resolved": resolve_engine(),
        "hermes_enabled": hermes_enabled(),
        "profile": HERMES_PROFILE,
        "levels": ["langgraph（默认，本进程 LangGraph 编排）",
                   "hermes（仅当 HERMES_API_BASE(S) 显式配置）",
                   "manual（Agent 被禁用/预算耗尽 → 转人工，不硬撑出结论）"],
        "guardrails": {"max_rounds_per_element": AGENT_MAX_ROUNDS_PER_ELEMENT,
                       "max_seconds_per_image": AGENT_MAX_SECONDS_PER_IMAGE,
                       "batch_sla_seconds_50_images": AGENT_BATCH_SLA_SECONDS,
                       "on_timeout": AGENT_TIMEOUT_ACTION,
                       "timing_note": "SLA 为 design_target（R10），实测以压测报告为准"},
        "hermes": hermes.engine_snapshot(),
    })


@router.post("/tasks", summary="整元素委托（后台线程 + 内存任务表）")
async def submit_task(req: TaskSubmitRequest):
    from api.retrieval.router import _layer_of

    try:
        layer = _layer_of(req.element_id)
    except ValueError as exc:
        return fail_response(str(exc), stage="agent")
    task_id = generate_id("tk_")
    run_id = new_run_id()
    with _LOCK:
        _TASKS[task_id] = {"task_id": task_id, "state": "running", "element_id": req.element_id,
                           "run_id": run_id, "engine": req.engine or resolve_engine(),
                           "submitted_at": time.time()}

    def worker() -> None:
        try:
            rounds = req.max_rounds or None
            result = retrieve_element(layer, enable_agent=True, agent_budget_rounds=rounds)
            with _LOCK:
                _TASKS[task_id].update(
                    state="finished", agent_used=result.agent_used, agent_engine=result.agent_engine,
                    escalated_to_human=result.escalated_to_human, in_gray_band=result.in_gray_band,
                    compare_count=result.compare_count,
                    top_score=result.hits[0].final_score if result.hits else 0.0,
                    elapsed=round(time.time() - _TASKS[task_id]["submitted_at"], 3))
        except Exception as exc:      # noqa: BLE001
            logger.exception("Agent 任务失败 task_id=%s", task_id)
            with _LOCK:
                _TASKS[task_id].update(state="failed", error=str(exc))

    threading.Thread(target=worker, name=f"agent-{task_id}", daemon=True).start()
    return ok_response({"task_id": task_id, "state": "running", "run_id": run_id,
                        "engine": _TASKS[task_id]["engine"]})


@router.post("/tasks/query", summary="查任务状态（unknown ≠ failed）")
async def query_task(req: TaskQueryRequest):
    with _LOCK:
        rec = _TASKS.get(req.task_id)
    if rec is None:
        return ok_response({"task_id": req.task_id, "state": "unknown",
                            "note": "本进程没有该任务记录（已重启或 task_id 不属于本实例）；"
                                    "不要当成 failed，由调用方决定是否重投"})
    return ok_response(rec)


@router.post("/tasks/wait", summary="阻塞等任务（有上限）")
async def wait_task(req: TaskQueryRequest,
                    timeout_seconds: float = Query(default=20.0, ge=0.5, le=120.0),
                    interval: float = Query(default=0.5, ge=0.05, le=5.0)):
    deadline = time.time() + timeout_seconds
    while time.time() < deadline:
        with _LOCK:
            rec = dict(_TASKS.get(req.task_id, {"task_id": req.task_id, "state": "unknown"}))
        if rec.get("state") in ("finished", "failed", "unknown"):
            return ok_response(rec)
        time.sleep(interval)
    return ok_response({**rec, "state": rec.get("state", "running"),
                        "timed_out": True,
                        "note": f"等待 {timeout_seconds}s 未结束；换查法或转人工，不无限等"})


@router.post("/hermes/probe", summary="直连 Hermes 探活（真发一轮对话，排障用）")
async def hermes_probe(prompt: str = Body(default="ping", embed=True),
                       timeout: float = Body(default=30.0, embed=True)):
    """真跑一遍 submit → wait：能出 reply 说明 profile/skills/网络三件事都通。

    未配置 HERMES_API_BASE 时 `_pick_base()` 会抛 HermesTaskError —— 这里
    当作**配置缺失**明确回失败（不是故障），避免运维误判为现网挂了。
    """
    if not hermes_enabled():
        return require(False, "HERMES_API_BASE(S) 未配置 → Hermes 未启用（这是配置缺失，不是故障）")
    try:
        submitted = hermes.submit_task(prompt)
        info = hermes.wait_task(submitted["task_id"], total_timeout=timeout, with_session=True)
    except hermes.HermesTaskError as exc:
        return fail_response(f"Hermes 不可用：{exc}", stage="hermes")
    except Exception as exc:      # noqa: BLE001
        logger.exception("Hermes 探活异常")
        return fail_response(f"Hermes 探活异常：{exc}", stage="hermes")
    ok, last, reply = info[:3]
    # 探活看的是"真回答"，不是"有没有回复"：网关会把上游报错也回成一条正常消息
    error = (last.get("result") or {}).get("error") or ""
    return ok_response({"task_id": submitted["task_id"], "profile": submitted["agent_id"],
                        "base": submitted["base"], "mode": submitted.get("mode", ""),
                        "finished": bool(ok), "healthy": bool(ok and reply and not error),
                        "reply_head": (reply or str(last))[:500], "error": error[:300],
                        "usage": (last.get("result") or {}).get("usage") or {},
                        "contract": {
                            "gateway": "GET /health → POST /v1/chat/completions(Bearer, stream=true)",
                            "session": "POST /api/session/new → POST /api/chat/start "
                                       "→ GET /api/chat/stream(SSE)"}})


@router.get("/hermes/profiles", summary="列出各节点可用的智能体身份（校准 HERMES_PROFILE）")
async def hermes_profiles():
    """别凭猜填 model 名：现网踩过 `GLM-4.6` 这种"看着像"的名字被网关 403。"""
    if not hermes_enabled():
        return require(False, "HERMES_API_BASE(S) 未配置 → Hermes 未启用（配置缺失，不是故障）")
    out = {}
    for base in hermes._configured_bases():
        try:
            out[base] = {"mode": hermes.resolve_mode(base), "profiles": hermes.list_profiles(base)}
        except Exception as exc:  # noqa: BLE001
            out[base] = {"mode": hermes.resolve_mode(base), "error": str(exc)[:200]}
    return ok_response({"configured_profile": HERMES_PROFILE, "nodes": out})
