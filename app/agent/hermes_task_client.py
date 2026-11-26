"""Hermes Agent 客户端（三段式 HTTP/SSE + profile cookie）—— 协议按现网实测校准。

⚠ 本客户端**默认可不启用**：`HERMES_API_BASE` 留空即整段绕行，走 LangGraph（§4.4 三级运行时）。
   这是从现网教训换来的设计（R2：99 曾整体不可达；现网 config 默认硬指 99 → "想回退也回不去"）。

协议（实测部署环境内的 Hermes 服务，形如 `http://<hermes-host>:8787`）：
    1) POST {base}/api/session/new  {"profile": <profile>}  -> session.session_id（Hermes 签发，不接受外部 id）
    2) POST {base}/api/chat/start   {"session_id","message"} -> stream_id
    3) GET  {base}/api/chat/stream?stream_id=...   (SSE)
  · **两次 POST 与 SSE 都必须带 cookie `hermes_profile=<profile>`**，否则会话不可见。
  · **profile 才是智能体**：不接受 per-request agent_id；session_id 每次新建。
  · **没有后台任务端点**（`POST /api/chat/task` = 404）→ submit 做成"本进程后台线程跑完整段
    对话 + 结果挂内存表"，wait 只是取回，从而对上暴露统一契约（前端零改造）。

多节点池：`HERMES_API_BASES`（逗号分隔）优先于 `HERMES_API_BASE`；每次 submit 随机挑一个，
**start/stream 必须锁同一 base**（session/stream 是节点本地状态，换节点必 404）。
失败节点进冷却表；**单节点时不冷却**（否则会把自己冷却到无人可选）。
换节点重试**只允许发生在会话尚未创建时**；会话建立后/ chat/start / SSE 阶段失败
不自动重跑（已烧 token，重跑把故障放大成双倍成本）。
"""
from __future__ import annotations

import json
import logging
import random
import threading
import time
import uuid
from typing import Any, Dict, List, Optional, Tuple

import httpx

from config import (
    HERMES_API_BASE,
    HERMES_API_BASES_RAW,
    HERMES_NODE_COOLDOWN,
    HERMES_PROFILE,
    HERMES_READ_STALL_TIMEOUT,
    HERMES_TASK_TIMEOUT,
    resolve_engine,
)

logger = logging.getLogger(__name__)

# 与参考工程同源：QwenpawTaskError 是同一个类，方便上层一处 except
QwenpawTaskError = RuntimeError
HermesTaskError = QwenpawTaskError

# ---------------------------------------------------------------- 节点池
_BASES_LOCK = threading.Lock()
_COOLDOWN: Dict[str, float] = {}


def hermes_enabled() -> bool:
    return bool(HERMES_API_BASE or HERMES_API_BASES_RAW)


def _configured_bases() -> List[str]:
    raw = HERMES_API_BASES_RAW or HERMES_API_BASE
    bases = [b.strip().rstrip("/") for b in raw.split(",") if b.strip()]
    if not bases:
        raise HermesTaskError("HERMES_API_BASE(S) 未配置：Hermes 引擎不可用（应走 langgraph）")
    return bases


def _mark_bad_base(base: str, reason: str = "") -> None:
    bases = _configured_bases()
    if len(bases) < 2:
        # 单节点不冷却：否则把自己冷却完就无人可选了
        logger.warning("[Hermes] 单节点模式，跳过冷却（节点=%s 原因=%s）", base, reason)
        return
    with _BASES_LOCK:
        _COOLDOWN[base] = time.time() + HERMES_NODE_COOLDOWN
    logger.warning("[Hermes] 节点进入冷却 %ds：%s（原因=%s）", HERMES_NODE_COOLDOWN, base, reason)


def _pick_base(exclude: Optional[str] = None) -> str:
    bases = _configured_bases()
    now = time.time()
    with _BASES_LOCK:
        alive = [b for b in bases if b != exclude and _COOLDOWN.get(b, 0) < now]
        if not alive:
            alive = [b for b in bases if b != exclude] or bases
        pool = [b for b in alive if _COOLDOWN.get(b, 0) < now] or alive
    return random.choice(pool)


def _profile() -> str:
    return HERMES_PROFILE


def _cookies() -> Dict[str, str]:
    # 缺这个 cookie 会话就"看不见"，是现网最早踩的坑
    return {"hermes_profile": _profile()}


# ---------------------------------------------------------------- 内存任务表
_RESULTS: Dict[str, Dict[str, Any]] = {}
_LOCK = threading.Lock()
_RESULT_TTL = 3600


def _put(task_id: str, **fields) -> None:
    with _LOCK:
        _gc_locked()
        rec = _RESULTS.setdefault(task_id, {})
        rec.update(fields)
        rec["touched"] = time.time()


def _get(task_id: str) -> Optional[dict]:
    with _LOCK:
        rec = _RESULTS.get(task_id)
        if rec:
            rec["touched"] = time.time()
        return rec


def _gc_locked() -> None:
    deadline = time.time() - _RESULT_TTL
    for key in [k for k, v in _RESULTS.items() if v.get("touched", 0) < deadline]:
        _RESULTS.pop(key, None)


# ---------------------------------------------------------------- SSE 解析
def _iter_sse_events(lines):
    """SSE 行流 → (event_type, data_dict)。以空行分帧，识别 event:/data:。"""
    event_type = None
    chunks: List[str] = []
    for line in lines:
        if line is None:
            continue
        if line == "":
            if chunks:
                raw = "".join(c.strip() for c in chunks)
                try:
                    yield event_type, json.loads(raw)
                except Exception:
                    yield event_type, {"raw": raw}
            event_type, chunks = None, []
            continue
        if line.startswith("event:"):
            event_type = line[6:].strip()
        elif line.startswith("data:"):
            chunks.append(line[5:])


def _delta_text(data: Dict[str, Any]) -> str:
    for key in ("text", "content", "delta"):
        v = data.get(key)
        if isinstance(v, str) and v:
            return v
    return ""


# ---------------------------------------------------------------- 一次完整对话
def _run_chat(task_id: str, prompt: str, base: str, local_session_id: str, user_id: str) -> None:
    """节点级容错：仅在"会话尚未创建"时换节点重试一次。"""
    bases = _configured_bases()
    tried: List[str] = []
    for _ in range(len(bases)):
        _put(task_id, _session_created=False)
        try:
            _run_chat_once(task_id, prompt, base, local_session_id, user_id)
            return
        except QwenpawTaskError as exc:
            rec = _get(task_id) or {}
            tried.append(base)
            if rec.get("_session_created") or len(bases) < 2:
                logger.error("[Hermes] 对话失败: task=%s base=%s err=%s", task_id, base, exc)
                _put(task_id, status="failed", finished=True, reply="", error=str(exc))
                return
            _mark_bad_base(base, str(exc)[:160])
            base = _pick_base(exclude=base)
            logger.warning("[Hermes] 换节点重试: task=%s 已试=%s 改用=%s 原因=%s",
                           task_id, ",".join(tried), base, str(exc)[:200])
    logger.error("[Hermes] 所有节点均已尝试失败: task=%s tried=%s", task_id, tried)
    _put(task_id, status="failed", finished=True, reply="",
         error=f"Hermes 对话失败（已试 {len(tried)} 个节点）")


def _run_chat_once(task_id: str, prompt: str, base: str, local_session_id: str, user_id: str) -> None:
    total = float(HERMES_TASK_TIMEOUT)
    stall = float(HERMES_READ_STALL_TIMEOUT)
    deadline = time.monotonic() + total
    text = ""
    got_full = False
    try:
        client = httpx.Client(timeout=httpx.Timeout(
            connect=20, read=min(stall, max(1.0, deadline - time.monotonic())), write=30, pool=30))
        try:
            # 1) 建会话（Hermes 自己签 session_id）
            resp = client.post(f"{base}/api/session/new", json={"profile": _profile()},
                               cookies=_cookies(), timeout=30)
            if resp.status_code != 200:
                raise QwenpawTaskError(f"Hermes 创建会话失败 HTTP {resp.status_code}: {resp.text[:200]}")
            hermes_sid = ((resp.json() or {}).get("session") or {}).get("session_id")
            if not hermes_sid:
                raise QwenpawTaskError(f"Hermes 创建会话响应缺少 session_id: {resp.text[:200]}")
            # 会话落地在这个节点：此后不得再换节点
            _put(task_id, hermes_session_id=hermes_sid, base=base, _session_created=True)

            # 2) 发起对话
            resp = client.post(f"{base}/api/chat/start",
                               json={"session_id": hermes_sid, "message": prompt},
                               cookies=_cookies(), timeout=30)
            if resp.status_code != 200:
                raise QwenpawTaskError(f"Hermes 发起对话失败 HTTP {resp.status_code}: {resp.text[:200]}")
            stream_id = (resp.json() or {}).get("stream_id")
            if not stream_id:
                raise QwenpawTaskError(f"Hermes 发起对话未返回 stream_id: {resp.text[:200]}")
            _put(task_id, hermes_session_id=hermes_sid, stream_id=stream_id)
            logger.info("[Hermes] 对话已发起: task=%s base=%s session=%s stream=%s user=%s",
                        task_id, base, hermes_sid, stream_id, user_id)

            # 3) 消费 SSE
            with client.stream("GET", f"{base}/api/chat/stream", params={"stream_id": stream_id},
                               headers={"Accept": "text/event-stream"}, cookies=_cookies()) as sresp:
                if sresp.status_code != 200:
                    raise QwenpawTaskError(f"Hermes 流接口 HTTP {sresp.status_code}")
                sresp.raise_for_status()
                for etype, data in _iter_sse_events(sresp.iter_lines()):
                    if etype in ("token", "message.delta"):
                        if not got_full:
                            text += _delta_text(data)
                    elif etype == "message":
                        full = data.get("output") or data.get("content")
                        if isinstance(full, str) and full:
                            # 全量回显：取更完整那份，避免与增量重复拼接
                            text = full if len(full) >= len(text) else text
                            got_full = True
                    elif etype == "error":
                        raise QwenpawTaskError(str(data.get("message") or data.get("error") or "Hermes 执行失败"))
                    elif etype in ("stream_end", "done", "title", "metering", "context_status"):
                        if etype in ("stream_end", "done"):
                            break
                    if time.monotonic() > deadline:
                        raise QwenpawTaskError(f"Hermes 对话超过总时长上限 {total:.0f}s")
        finally:
            client.close()
        logger.info("[Hermes] 对话完成: task=%s base=%s reply_chars=%d", task_id, base, len(text))
        _put(task_id, status="finished", finished=True, reply=(text or "").strip(), error="")
    except httpx.ReadTimeout as exc:
        # 静默超时但有产出 → 按已结束取已收集文本
        logger.warning("[Hermes] 读流静默超时，取已收集文本: task=%s chars=%d", task_id, len(text))
        _put(task_id, status="finished" if text else "failed", finished=True,
             reply=(text or "").strip(), error="" if text else f"Hermes 读流静默超时: {exc}")
    except QwenpawTaskError:
        raise        # 交给 _run_chat 决定换节点还是失败
    except Exception as exc:  # noqa: BLE001
        logger.exception("[Hermes] 对话异常: task=%s", task_id)
        _put(task_id, status="failed", finished=True, reply="", error=f"Hermes 对话失败：{exc}")


# ------------------------------------------------ 同会话续聊（补救/追问用）
def chat_in_session(hermes_session_id: str, prompt: str, base: Optional[str] = None,
                    timeout: Optional[float] = None) -> str:
    """**必须传回会话所在节点 base**（session 是节点本地状态，换节点必 404）。"""
    base = (base or _pick_base()).rstrip("/")
    task_id = f"inline_{uuid.uuid4().hex[:12]}"
    _run_chat_once(task_id, prompt, base, hermes_session_id, "system")
    rec = _get(task_id) or {}
    return rec.get("reply", "")


# ============================================================ 对上统一契约
def submit_task(prompt: str, user_id: Optional[str] = None, session_id: Optional[str] = None,
                agent_id: Optional[str] = None, timeout: float = 30.0) -> Dict[str, Any]:
    """提交任务（本进程后台线程跑完整段对话；Hermes 无后台任务端点，404 已实测）。

    `agent_id` 被**忽略**：Hermes 侧 profile 才是智能体。返回 engine 字段供上层如实上报。
    """
    task_id = f"sj_{uuid.uuid4().hex[:16]}"
    base = _pick_base()
    _put(task_id, status="submitted", finished=False, reply="", user_id=user_id or "",
         prompt=prompt, agent_id=_profile(), base=base, local_session_id=session_id or task_id)
    thread = threading.Thread(
        target=_run_chat, args=(task_id, prompt, base, session_id or task_id, user_id or "anonymous"),
        name=f"hermes-{task_id}", daemon=True,
    )
    thread.start()
    logger.info("[Hermes] submit task=%s profile=%s base=%s", task_id, _profile(), base)
    return {"task_id": task_id, "agent_id": _profile(), "session_id": session_id or task_id,
            "engine": "hermes", "base": base, "raw": {"submitted": True}}


def query_task(task_id: str, agent_id: Optional[str] = None, timeout: float = 20.0) -> Dict[str, Any]:
    rec = _get(task_id) or {}
    status = rec.get("status", "unknown")
    info = {"task_id": task_id, "status": status, "engine": "hermes",
            "result": {"reply": rec.get("reply", ""), "error": rec.get("error", ""),
                       "hermes_session_id": rec.get("hermes_session_id", ""),
                       "base": rec.get("base", "")}}
    if rec.get("error"):
        info["error"] = rec["error"]
    return info


def is_finished(info: Dict[str, Any]) -> bool:
    status = (info or {}).get("status", "")
    if status in ("finished", "failed", "cancelled", "canceled", "done"):
        return True
    return isinstance((info or {}).get("result"), dict) and bool(
        ((info or {}).get("result") or {}).get("reply"))


def wait_task(task_id: str, agent_id: Optional[str] = None, total_timeout: Optional[float] = None,
              poll_interval: Optional[float] = None, with_session: bool = False):
    """轮询取回。with_session=True 时返回五元组（多返 hermes_session_id 与 base，供续聊）。"""
    total = float(total_timeout or HERMES_TASK_TIMEOUT)
    interval = float(poll_interval or 2.0)
    deadline = time.time() + total
    last: Dict[str, Any] = {}
    while time.time() < deadline:
        last = query_task(task_id, agent_id)
        if is_finished(last):
            reply = ((last.get("result") or {}).get("reply") or "").strip()
            if reply:
                with _LOCK:
                    _RESULTS.pop(task_id, None)      # 取走即回收
            if with_session:
                return True, last, reply, last["result"].get("hermes_session_id", ""), \
                    last["result"].get("base", "")
            return True, last, reply
        time.sleep(interval)
    logger.warning("[Hermes] wait_task 超时 task=%s (%.0fs)", task_id, total)
    if with_session:
        return False, last, "", "", ""
    return False, last, ""


def engine_snapshot() -> Dict[str, Any]:
    bases = _configured_bases() if hermes_enabled() else []
    now = time.time()
    return {"enabled": hermes_enabled(), "engine": resolve_engine(), "profile": _profile(),
            "bases": bases, "cooling": {b: round(v - now, 1) for b, v in _COOLDOWN.items() if v > now},
            "inflight_tasks": len(_RESULTS)}
