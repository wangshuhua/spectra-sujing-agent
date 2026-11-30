"""Hermes Agent 客户端 —— 双形态协议，按 `HERMES_MODE` 选择，对上暴露同一套 submit/wait 契约。

⚠ 本客户端**默认可不启用**：`HERMES_API_BASE` 留空即整段绕行，走 LangGraph（§4.4 三级运行时）。
   这是从现网教训换来的设计（R2：99 曾整体不可达；现网 config 默认硬指 99 → "想回退也回不去"）。

形态 A —— `gateway`（OpenAI 兼容网关；153 现网 `/root/sw/hermes-spectra`，agent v0.22.5，8642）：
    1) GET  {base}/health                     -> {"status":"ok","platform":"hermes-agent"}（用于 auto 探测）
    2) GET  {base}/v1/models                  -> data[].id 即 profile 名（HERMES_PROFILE 的校准来源）
    3) POST {base}/v1/chat/completions        {"model":<profile>,"messages":[...],"stream":true|false}
       鉴权 `Authorization: Bearer <HERMES_API_KEY>`（= 部署侧 API_SERVER_KEY）；
       多模态直接走 content=[{type:text},{type:image_url}]（11-30 实测 Agent 层透传可用）。
    4) 会话：网关形态**没有** session/new。自造 thread_id 并把首轮完整对话回放进 messages，
       从而在两种形态下都支持"同会话续聊"（chat_in_session）。
    ⚠ 上游网关有 nginx 体积上限（曾因此 413 打断过整条会话）：**禁止**把大图塞进 messages，
       图必须先落到工作存储、以引用/URL 形式交给 Agent。

形态 B —— `session`（三段式 WebUI BFF，形如 `http://<host>:8787`）：
    1) POST {base}/api/session/new  {"profile": <profile>}  -> session.session_id（Hermes 签发，不接受外部 id）
    2) POST {base}/api/chat/start   {"session_id","message"} -> stream_id
    3) GET  {base}/api/chat/stream?stream_id=...   (SSE)
    · **两次 POST 与 SSE 都必须带 cookie `hermes_profile=<profile>`**，否则会话不可见。
    · **profile 才是智能体**：不接受 per-request agent_id；session_id 每次新建。

两型共有：**都没有后台任务端点**（`POST /api/chat/task` = 404）→ submit 做成"本进程后台线程
跑完整段对话 + 结果挂内存表"，wait 只是取回，从而对上暴露统一契约（前端零改造）。

多节点池：`HERMES_API_BASES`（逗号分隔）优先于 `HERMES_API_BASE`；每次 submit 随机挑一个，
**一轮对话的 start/stream 必须锁同一 base**（session/stream 是节点本地状态，换节点必 404）。
失败节点进冷却表；**单节点时不冷却**（否则会把自己冷却到无人可选）。
换节点重试**只允许发生在会话尚未创建时**；会话建立后失败不自动重跑（已烧 token，
重跑把故障放大成双倍成本）。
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
    HERMES_API_KEY,
    HERMES_API_BASES_RAW,
    HERMES_HEALTH_PATH,
    HERMES_MODE,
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

# ---------------------------------------------------------------- 节点池 / 形态
_BASES_LOCK = threading.Lock()
_COOLDOWN: Dict[str, float] = {}
_MODE_CACHE: Dict[str, str] = {}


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


def _headers() -> Dict[str, str]:
    # gateway 形态的鉴权。key 为空时也要发出这个头（值为空串）→ 网关回 401，
    # 比"看起来连通但其实没带身份"更好诊断。
    return {"Authorization": "Bearer " + (HERMES_API_KEY or "")}


def resolve_mode(base: str, refresh: bool = False) -> str:
    """探测节点形态：gateway / session。显式 HERMES_MODE 优先于探测。

    为什么要探测而不是写死：同一份代码要同时对上 153 的 OpenAI 兼容网关和
    46/99 的三段式 BFF；写死一个必在另一个上全 404。
    """
    base = base.rstrip("/")
    if HERMES_MODE in ("gateway", "session"):
        return HERMES_MODE
    if not refresh:
        with _BASES_LOCK:
            hit = _MODE_CACHE.get(base)
        if hit:
            return hit
    mode = "session"       # 探测不出来 → 保守按三段式（历史形态）走
    try:
        r = httpx.get(base + HERMES_HEALTH_PATH, timeout=6.0)
        if r.status_code == 200:
            try:
                body = r.json()
            except Exception:
                body = {}
            if isinstance(body, dict) and body.get("platform") == "hermes-agent":
                mode = "gateway"
    except Exception as exc:  # noqa: BLE001
        logger.warning("[Hermes] 形态探测失败 base=%s（按 session 处理）：%s", base, exc)
    with _BASES_LOCK:
        _MODE_CACHE[base] = mode
    logger.info("[Hermes] 节点形态 base=%s mode=%s", base, mode)
    return mode


def list_profiles(base: Optional[str] = None, timeout: float = 10.0) -> List[str]:
    """列出节点上的智能体身份，用来校准 HERMES_PROFILE（不要凭猜填 model 名）。"""
    base = (base or _pick_base()).rstrip("/")
    if resolve_mode(base) == "gateway":
        r = httpx.get(base + "/v1/models", headers=_headers(), timeout=timeout)
        r.raise_for_status()
        return [d.get("id", "") for d in (r.json() or {}).get("data", []) if d.get("id")]
    r = httpx.get(base + "/api/profiles", cookies=_cookies(), timeout=timeout)
    r.raise_for_status()
    payload = r.json() or {}
    rows = payload.get("profiles") if isinstance(payload, dict) else payload
    out: List[str] = []
    for row in rows or []:
        if isinstance(row, dict):
            out.append(str(row.get("name") or row.get("profile") or row.get("id") or ""))
        else:
            out.append(str(row))
    return [o for o in out if o]


# ---------------------------------------------------------------- 内存任务表
# 两张表分开是必须的：任务记录"取走即回收"，而网关形态的会话历史要活到 TTL 结束。
# 早期把 history 挂在 task_id 上，wait_task 一回收，多轮上下文就凭空消失了。
_RESULTS: Dict[str, Dict[str, Any]] = {}
_THREADS: Dict[str, Dict[str, Any]] = {}
_LOCK = threading.Lock()
_RESULT_TTL = 3600
_THREAD_TTL = 7200

# 网关形态没有服务端会话，续聊历史只能自己存：条数封顶，防 token 线性膨胀
_HISTORY_MAX = 24
# 同时保活的会话数上限：超出按最久未活动淘汰（避免长时间运行后无界增长）
_THREADS_MAX = 256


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


def _thread_messages(thread_id: str) -> List[Dict[str, Any]]:
    with _LOCK:
        return list((_THREADS.get(thread_id) or {}).get("messages") or [])


def _thread_touch(thread_id: str) -> None:
    with _LOCK:
        if thread_id in _THREADS:
            _THREADS[thread_id]["touched"] = time.time()


def _thread_append(thread_id: str, messages: List[Dict[str, Any]]) -> None:
    """整轮回放到会话桶（只放文本：图走引用，既避 413 也让 history 有界）。"""
    if not thread_id:
        return
    with _LOCK:
        rec = _THREADS.setdefault(thread_id, {"messages": []})
        bucket = rec.setdefault("messages", [])
        for msg in messages:
            if isinstance(msg, dict) and msg.get("role") and msg.get("content"):
                bucket.append({"role": msg["role"],
                               "content": msg["content"] if isinstance(msg["content"], str)
                               else _preview(msg["content"])})
        if len(bucket) > _HISTORY_MAX:
            del bucket[: len(bucket) - _HISTORY_MAX]
        rec["touched"] = time.time()
        for stale in [k for k, v in _THREADS.items() if v.get("touched", 0) < time.time() - _THREAD_TTL]:
            _THREADS.pop(stale, None)
        if len(_THREADS) > _THREADS_MAX:
            oldest = sorted(_THREADS.items(), key=lambda kv: kv[1].get("touched", 0))
            for key, _ in oldest[: len(_THREADS) - _THREADS_MAX]:
                _THREADS.pop(key, None)


def _gc_locked() -> None:
    # 调用方必须已持锁
    deadline = time.time() - _RESULT_TTL
    for key in [k for k, v in _RESULTS.items() if v.get("touched", 0) < deadline]:
        _RESULTS.pop(key, None)
    tdeadline = time.time() - _THREAD_TTL
    for key in [k for k, v in _THREADS.items() if v.get("touched", 0) < tdeadline]:
        _THREADS.pop(key, None)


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
                if raw == "[DONE]":       # OpenAI 流式收尾哨兵
                    yield event_type, {"_done": True}
                else:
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


def _gateway_error_from_body(obj: Any) -> str:
    """网关把上游报错塞进 200 响应体（Hermes 约定）→ 必须查，否则会把错误文本当回答用。"""
    if not isinstance(obj, dict):
        return ""
    h = obj.get("hermes")
    if isinstance(h, dict) and (h.get("failed") or h.get("completed") is False):
        return str(h.get("error") or "Hermes 未给出错误详情")
    if obj.get("error"):
        err = obj["error"]
        return str(err.get("message") if isinstance(err, dict) else err)
    ch = (obj.get("choices") or [{}])[0]
    if ch.get("finish_reason") == "error":
        return str((ch.get("message") or {}).get("content") or "Hermes 回复 finish_reason=error")
    return ""


def _stream_error_from_data(data: Dict[str, Any]) -> str:
    if not isinstance(data, dict):
        return ""
    if data.get("error"):
        err = data["error"]
        return str(err.get("message") if isinstance(err, dict) else err)
    if data.get("hermes") and isinstance(data["hermes"], dict) and data["hermes"].get("failed"):
        return str(data["hermes"].get("error") or "Hermes 流内错误")
    return ""


# ---------------------------------------------------------------- 对话内容构造
def _content(prompt: Any) -> Any:
    """str → 纯文本；dict/list → OpenAI 多模态 content 数组（原样透传）。

    注意 image_url 只放**小图或网关可达的 URL**：上游 nginx 有体积上限（413 事故）。
    """
    if isinstance(prompt, str):
        return prompt
    if isinstance(prompt, list):
        return prompt
    if isinstance(prompt, dict):
        parts: List[Dict[str, Any]] = []
        if prompt.get("text"):
            parts.append({"type": "text", "text": str(prompt["text"])})
        for ref in prompt.get("image_refs") or []:
            parts.append({"type": "image_url", "image_url": {"url": ref}})
        if not parts:
            raise HermesTaskError("多模态 prompt 既无 text 也无 image_refs")
        return parts
    raise HermesTaskError(f"不支持的 prompt 类型：{type(prompt).__name__}")


def _messages(history: Optional[List[Dict[str, Any]]], prompt: Any) -> List[Dict[str, Any]]:
    msgs: List[Dict[str, Any]] = []
    for turn in history or []:
        role = turn.get("role")
        if role in ("system", "user", "assistant") and turn.get("content") is not None:
            msgs.append({"role": role, "content": turn["content"]})
    msgs.append({"role": "user", "content": _content(prompt)})
    return msgs


# ---------------------------------------------------------------- 一次完整对话
def _history_for(thread_id):
    """网关形态无服务端会话：历史存在 _THREADS 会话桶里（**不能**放 _RESULTS，
    那个 wait_task 取走即回收，会让第二轮起上下文凭空消失）。"""
    return _thread_messages(thread_id) if thread_id else []


def _append_history(thread_id, user_text, reply):
    """把整轮对话回放进会话桶，供续聊使用。"""
    turns = [{"role": "user", "content": user_text}]
    if reply:
        turns.append({"role": "assistant", "content": reply})
    _thread_append(thread_id, turns)


def _run_chat(task_id, prompt, base, local_session_id, user_id):
    """节点级容错：仅在"会话尚未创建"时换节点重试一次。"""
    bases = _configured_bases()
    tried = []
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
         error="Hermes 对话失败（已试 %d 个节点）" % len(tried))


def _run_chat_once(task_id, prompt, base, local_session_id, user_id, history=None):
    """按节点形态分发。history 仅网关形态使用（同会话续聊时回放）。"""
    base = base.rstrip("/")
    if resolve_mode(base) == "gateway":
        _run_gateway_turn(task_id, prompt, base, local_session_id, user_id, history)
    else:
        _run_session_turn(task_id, prompt, base, local_session_id, user_id)


# ---------------------------------------------------- 形态 A：OpenAI 兼容网关
def _run_gateway_turn(task_id, prompt, base, thread_id, user_id, history=None):
    total = float(HERMES_TASK_TIMEOUT)
    stall = float(HERMES_READ_STALL_TIMEOUT)
    deadline = time.monotonic() + total
    text = ""
    usage = {}
    done = False          # 收到 OpenAI 约定的 data: [DONE] 才算完整结束
    client = None
    try:
        client = httpx.Client(timeout=httpx.Timeout(
            connect=20, read=min(stall, max(1.0, deadline - time.monotonic())), write=60, pool=30))
        payload = {"model": _profile(), "messages": _messages(history, prompt),
                   "stream": True, "user": user_id or "anonymous"}
        if thread_id:
            payload["user"] = "%s::%s" % (user_id or "anonymous", thread_id)
        with client.stream("POST", base + "/v1/chat/completions", json=payload,
                           headers=dict(_headers(), Accept="text/event-stream")) as resp:
            if resp.status_code in (401, 403):
                resp.read()
                raise QwenpawTaskError(
                    "Hermes 网关鉴权失败 HTTP %d：检查 HERMES_API_KEY（= 部署侧 API_SERVER_KEY）"
                    "与 model=%s 是否有效" % (resp.status_code, _profile()))
            if resp.status_code == 413:
                resp.read()
                raise QwenpawTaskError(
                    "Hermes 网关 413：请求体超过上游 nginx 上限 —— 图必须走引用/URL，"
                    "不要把 base64 大图塞进 messages")
            if resp.status_code != 200:
                raise QwenpawTaskError("Hermes 网关 HTTP %d: %s" % (
                    resp.status_code, resp.read().decode(errors="ignore")[:200]))
            # 请求已发出 = 可能已烧 token，此后不得换节点重跑
            _put(task_id, mode="gateway", base=base, _session_created=True,
                 hermes_session_id=thread_id)
            for etype, data in _iter_sse_events(resp.iter_lines()):
                if data.get("_done"):
                    done = True
                    continue
                if data.get("usage"):
                    usage = data["usage"]
                err = _stream_error_from_data(data)
                if err:
                    raise QwenpawTaskError("Hermes 网关流内错误：%s" % err[:200])
                choices = data.get("choices") or []
                if not choices:
                    continue
                piece = (choices[0].get("delta") or {}).get("content")
                if isinstance(piece, str):
                    text += piece
                elif isinstance(choices[0].get("message"), dict):
                    full = choices[0]["message"].get("content")
                    if isinstance(full, str) and len(full) >= len(text):
                        text = full          # 非流式退化：全量那份覆盖，别和增量重复拼
                if time.monotonic() > deadline:
                    raise QwenpawTaskError("Hermes 网关对话超过总时长上限 %.0fs" % total)
        if not text.strip():
            raise QwenpawTaskError("Hermes 网关返回空回复（流被提前关闭）")
        if not done:
            # 流没收到 [DONE] → 多半是上游超时被腰斩。此时**不写会话历史**：
            # 半截回复进了 history，会污染后续每一轮。
            logger.warning("[Hermes] gateway 流未正常收尾: task=%s thread=%s chars=%d",
                           task_id, thread_id, len(text))
        else:
            _append_history(thread_id, _preview(prompt), text)
        logger.info("[Hermes] gateway 对话完成: task=%s base=%s thread=%s chars=%d pt=%s done=%s",
                    task_id, base, thread_id, len(text), usage.get("prompt_tokens"), done)
        _put(task_id, status="finished", finished=True, reply=text.strip(), error="", usage=usage)
    except httpx.ReadTimeout as exc:
        # 静默超时但有产出 → 按已结束取已收集文本（别把已经说出来的话丢掉）
        logger.warning("[Hermes] gateway 读流静默超时: task=%s chars=%d", task_id, len(text))
        _put(task_id, status="finished" if text.strip() else "failed", finished=True,
             reply=(text or "").strip(),
             error="" if text.strip() else "Hermes 读流静默超时：%s" % exc)
    except QwenpawTaskError:
        raise
    except Exception as exc:  # noqa: BLE001
        logger.exception("[Hermes] gateway 对话异常: task=%s", task_id)
        _put(task_id, status="failed", finished=True, reply="", error="Hermes 网关对话失败：%s" % exc)
    finally:
        if client is not None:
            client.close()


def _preview(prompt):
    """写历史用的文本预览：多模态只留文字，图退化成占位（省 token + 避 413）。"""
    if isinstance(prompt, str):
        return prompt
    if isinstance(prompt, dict):
        return str(prompt.get("text") or "")
    if isinstance(prompt, list):
        out = [p.get("text", "") for p in prompt if isinstance(p, dict) and p.get("type") == "text"]
        if any(isinstance(p, dict) and p.get("type") == "image_url" for p in prompt):
            out.append("[image]")
        return " ".join(o for o in out if o)
    return str(prompt)


def _send_gateway_once(base, prompt, history=None, user_id="anonymous", total=None):
    """非流式一次性调用（排障/短对话用；长对话走 _run_gateway_turn 的流式）。"""
    payload = {"model": _profile(), "messages": _messages(history, prompt), "stream": False,
               "user": user_id or "anonymous"}
    resp = httpx.post(base.rstrip("/") + "/v1/chat/completions", json=payload, headers=_headers(),
                      timeout=min(float(total or HERMES_READ_STALL_TIMEOUT),
                                  float(HERMES_READ_STALL_TIMEOUT)))
    if resp.status_code in (401, 403):
        raise QwenpawTaskError(
            "Hermes 网关鉴权失败 HTTP %d：检查 HERMES_API_KEY / model=%s"
            % (resp.status_code, _profile()))
    if resp.status_code == 413:
        raise QwenpawTaskError("Hermes 网关 413：请求体超上游上限，图必须走引用而非内联 base64")
    resp.raise_for_status()
    obj = resp.json() or {}
    err = _gateway_error_from_body(obj)
    if err:
        raise QwenpawTaskError("Hermes 网关错误（HTTP 200 体内）：%s" % err[:300])
    ch = (obj.get("choices") or [{}])[0]
    return str((ch.get("message") or {}).get("content") or ""), (obj.get("usage") or {})


# ---------------------------------------------------- 形态 B：三段式 WebUI BFF
def _run_session_turn(task_id, prompt, base, local_session_id, user_id):
    total = float(HERMES_TASK_TIMEOUT)
    stall = float(HERMES_READ_STALL_TIMEOUT)
    deadline = time.monotonic() + total
    text = ""
    got_full = False
    message = _preview(prompt)     # 三段式 BFF 只吃纯文本 message
    client = None
    try:
        client = httpx.Client(timeout=httpx.Timeout(
            connect=20, read=min(stall, max(1.0, deadline - time.monotonic())), write=30, pool=30))
        # 1) 建会话（Hermes 自己签 session_id）
        resp = client.post(base + "/api/session/new", json={"profile": _profile()},
                           cookies=_cookies(), timeout=30)
        if resp.status_code != 200:
            raise QwenpawTaskError("Hermes 创建会话失败 HTTP %d: %s"
                                   % (resp.status_code, resp.text[:200]))
        hermes_sid = ((resp.json() or {}).get("session") or {}).get("session_id")
        if not hermes_sid:
            raise QwenpawTaskError("Hermes 创建会话响应缺少 session_id: %s" % resp.text[:200])
        # 会话落地在这个节点：此后不得再换节点
        _put(task_id, hermes_session_id=hermes_sid, base=base, mode="session",
             _session_created=True)

        # 2) 发起对话
        resp = client.post(base + "/api/chat/start",
                           json={"session_id": hermes_sid, "message": message},
                           cookies=_cookies(), timeout=30)
        if resp.status_code != 200:
            raise QwenpawTaskError("Hermes 发起对话失败 HTTP %d: %s"
                                   % (resp.status_code, resp.text[:200]))
        stream_id = (resp.json() or {}).get("stream_id")
        if not stream_id:
            raise QwenpawTaskError("Hermes 发起对话未返回 stream_id: %s" % resp.text[:200])
        _put(task_id, hermes_session_id=hermes_sid, stream_id=stream_id)
        logger.info("[Hermes] 对话已发起: task=%s base=%s session=%s stream=%s user=%s",
                    task_id, base, hermes_sid, stream_id, user_id)

        # 3) 消费 SSE
        with client.stream("GET", base + "/api/chat/stream", params={"stream_id": stream_id},
                           headers={"Accept": "text/event-stream"}, cookies=_cookies()) as sresp:
            if sresp.status_code != 200:
                raise QwenpawTaskError("Hermes 流接口 HTTP %d" % sresp.status_code)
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
                    raise QwenpawTaskError(str(data.get("message") or data.get("error")
                                               or "Hermes 执行失败"))
                elif etype in ("stream_end", "done", "title", "metering", "context_status"):
                    if etype in ("stream_end", "done"):
                        break
                if time.monotonic() > deadline:
                    raise QwenpawTaskError("Hermes 对话超过总时长上限 %.0fs" % total)
        logger.info("[Hermes] session 对话完成: task=%s base=%s reply_chars=%d",
                    task_id, base, len(text))
        _put(task_id, status="finished", finished=True, reply=(text or "").strip(), error="")
    except httpx.ReadTimeout as exc:
        # 静默超时但有产出 → 按已结束取已收集文本
        logger.warning("[Hermes] 读流静默超时，取已收集文本: task=%s chars=%d", task_id, len(text))
        _put(task_id, status="finished" if text else "failed", finished=True,
             reply=(text or "").strip(),
             error="" if text else "Hermes 读流静默超时: %s" % exc)
    except QwenpawTaskError:
        raise        # 交给 _run_chat 决定换节点还是失败
    except Exception as exc:  # noqa: BLE001
        logger.exception("[Hermes] 对话异常: task=%s", task_id)
        _put(task_id, status="failed", finished=True, reply="",
             error="Hermes 对话失败：%s" % exc)
    finally:
        if client is not None:
            client.close()


# ------------------------------------------------ 同会话续聊（补救/追问用）
def chat_in_session(hermes_session_id, prompt, base=None, timeout=None):
    """续聊。

    · session 形态：**必须传回会话所在节点 base**（session 是节点本地状态，换节点必 404）；
    · gateway 形态：hermes_session_id 是我们自造的 thread_id，历史从内存表回放，
      同样锁原 base（base 记在内存表里，取不到时才现挑）。
    """
    rec = _get(hermes_session_id) or {}
    base = (base or rec.get("base") or _pick_base()).rstrip("/")
    history = None
    if resolve_mode(base) == "gateway":
        history = _history_for(hermes_session_id)
        _thread_touch(hermes_session_id)
    task_id = "inline_%s" % uuid.uuid4().hex[:12]
    _run_chat_once(task_id, prompt, base, hermes_session_id, "system", history)
    rec = _get(task_id) or {}
    return rec.get("reply", "")


# ============================================================ 对上统一契约
def submit_task(prompt, user_id=None, session_id=None, agent_id=None, timeout=30.0):
    """提交任务（本进程后台线程跑完整段对话；两种形态都没有后台任务端点，404 已实测）。

    `agent_id` 被**忽略**：Hermes 侧 profile 才是智能体。返回 engine 字段供上层如实上报。
    `session_id` 传了 → 作为续聊 thread（仅网关形态有内存历史可回放）。
    """
    task_id = "sj_%s" % uuid.uuid4().hex[:16]
    base = _pick_base()
    mode = resolve_mode(base)
    thread_id = session_id or task_id
    history = _history_for(session_id) if (session_id and mode == "gateway") else None
    if session_id and mode != "gateway":
        # 三段式的服务端会话由 Hermes 自己持有（session_id 是它签的），
        # 我们自造的 thread_id 在那边没有意义 → 明确说明，别假装续上了
        logger.warning("[Hermes] session 形态不支持本地续聊历史：session_id=%s 将被当作"
                       "新会话的本地标识（要续聊请传 Hermes 签发的 hermes_session_id 并"
                       "走 chat_in_session）", session_id)
    _put(task_id, status="submitted", finished=False, reply="", user_id=user_id or "",
         prompt=_preview(prompt), agent_id=_profile(), base=base, mode=mode,
         local_session_id=thread_id)
    if session_id and mode == "gateway":
        _thread_touch(thread_id)               # 会话续期（历史在 _THREADS，不在任务表）
    thread = threading.Thread(
        target=_run_chat, args=(task_id, prompt, base, thread_id, user_id or "anonymous"),
        name="hermes-%s" % task_id, daemon=True,
    )
    thread.start()
    logger.info("[Hermes] submit task=%s profile=%s base=%s mode=%s", task_id, _profile(), base, mode)
    return {"task_id": task_id, "agent_id": _profile(), "session_id": thread_id,
            "engine": "hermes", "base": base, "mode": mode, "raw": {"submitted": True}}


def query_task(task_id, agent_id=None, timeout=20.0):
    rec = _get(task_id) or {}
    status = rec.get("status", "unknown")
    info = {"task_id": task_id, "status": status, "engine": "hermes",
            "result": {"reply": rec.get("reply", ""), "error": rec.get("error", ""),
                       "hermes_session_id": rec.get("hermes_session_id", ""),
                       "mode": rec.get("mode", ""), "usage": rec.get("usage") or {},
                       "base": rec.get("base", "")}}
    if rec.get("error"):
        info["error"] = rec["error"]
    return info


def is_finished(info):
    status = (info or {}).get("status", "")
    if status in ("finished", "failed", "cancelled", "canceled", "done"):
        return True
    return isinstance((info or {}).get("result"), dict) and bool(
        ((info or {}).get("result") or {}).get("reply"))


def wait_task(task_id, agent_id=None, total_timeout=None, poll_interval=None, with_session=False):
    """轮询取回。with_session=True 时返回五元组（多返 hermes_session_id 与 base，供续聊）。"""
    total = float(total_timeout or HERMES_TASK_TIMEOUT)
    interval = float(poll_interval or 2.0)
    deadline = time.time() + total
    last = {}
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


def engine_snapshot():
    bases = _configured_bases() if hermes_enabled() else []
    now = time.time()
    return {"enabled": hermes_enabled(), "engine": resolve_engine(), "profile": _profile(),
            "mode": HERMES_MODE, "modes": {b: _MODE_CACHE.get(b, "") for b in bases},
            "auth": "bearer" if HERMES_API_KEY else "none",
            "bases": bases,
            "cooling": {b: round(v - now, 1) for b, v in _COOLDOWN.items() if v > now},
            "inflight_tasks": len(_RESULTS)}
