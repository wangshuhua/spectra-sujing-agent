"""Hermes 双形态客户端的离线单测（不打真实网络）。

11-30 在 153 实测：新部署是 OpenAI 兼容网关（/v1/chat/completions + Bearer），
旧的三段式 `/api/session/new` 在其上**全 404**。本文件锁住两件事：
  · 形态探测不会把网关当三段式（否则线上必 404）；
  · 网关形态的多轮上下文有自己的会话桶，不依赖会被回收的任务表。
"""
import json

import pytest

import config
from app.agent import hermes_task_client as htc

BASE = "http://hermes.test:8642"


@pytest.fixture(autouse=True)
def _clean_state(monkeypatch):
    monkeypatch.setattr(htc, "HERMES_MODE", "auto")
    monkeypatch.setattr(htc, "HERMES_API_KEY", "test-key")
    monkeypatch.setattr(htc, "HERMES_PROFILE", "hermes-agent")
    htc._RESULTS.clear()
    htc._THREADS.clear()
    htc._MODE_CACHE.clear()
    yield
    htc._RESULTS.clear()
    htc._THREADS.clear()
    htc._MODE_CACHE.clear()


# --------------------------------------------------------------------------- 形态探测
def test_mode_probe_detects_gateway_from_health_platform(monkeypatch):
    """`platform == "hermes-agent"` 是网关形态的指纹；只看 200 会把 BFF 也误判成网关。"""
    calls = {}

    class Resp:
        status_code = 200

        def json(self):
            return {"status": "ok", "platform": "hermes-agent", "version": "0.22.5"}

    def fake_get(url, **kw):
        calls["url"] = url
        return Resp()

    monkeypatch.setattr(htc.httpx, "get", fake_get)
    assert htc.resolve_mode(BASE) == "gateway"
    assert calls["url"] == BASE + htc.HERMES_HEALTH_PATH


def test_mode_probe_falls_back_to_session_for_bff(monkeypatch):
    class Resp:
        status_code = 200

        def json(self):
            return {"ok": True}          # 三段式 BFF 的 /health 没有 platform 字段

    monkeypatch.setattr(htc.httpx, "get", lambda url, **kw: Resp())
    assert htc.resolve_mode(BASE) == "session"


def test_mode_probe_failure_is_not_fatal(monkeypatch):
    def boom(url, **kw):
        raise RuntimeError("connection refused")

    monkeypatch.setattr(htc.httpx, "get", boom)
    assert htc.resolve_mode(BASE) == "session"      # 探不出来 → 保守按历史形态


def test_explicit_mode_wins_over_probe(monkeypatch):
    monkeypatch.setattr(htc, "HERMES_MODE", "session")
    monkeypatch.setattr(htc.httpx, "get",
                        lambda url, **kw: (_ for _ in ()).throw(AssertionError("不该发探测请求")))
    assert htc.resolve_mode(BASE) == "session"


# --------------------------------------------------------------------------- 鉴权头
def test_bearer_header_always_present():
    """key 为空也要发头：宁可拿到 401，也别"看着连通其实没带身份"。"""
    assert htc._headers()["Authorization"] == "Bearer test-key"
    htc.HERMES_API_KEY = ""
    assert htc._headers()["Authorization"].startswith("Bearer")


# --------------------------------------------------------------------------- 会话历史
def test_history_survives_task_reclaim():
    """回归：历史曾挂在 task_id 上，wait_task 取走即回收 → 第二轮上下文凭空消失。"""
    tid = "thread_a"
    htc._append_history(tid, "记住 4721", "记住")
    task_id = "sj_x"
    htc._put(task_id, status="submitted", touched=0)
    with htc._LOCK:
        htc._RESULTS.pop(task_id, None)
    assert htc._history_for(tid) == [{"role": "user", "content": "记住 4721"},
                                     {"role": "assistant", "content": "记住"}]


def test_history_is_capped():
    for i in range(htc._HISTORY_MAX + 20):
        htc._append_history("thread_cap", "q%d" % i, "a%d" % i)
    assert len(htc._thread_messages("thread_cap")) == htc._HISTORY_MAX
    # 淘汰从最老的开始，最近一轮必须还在
    assert htc._thread_messages("thread_cap")[-1]["content"] == "a%d" % (htc._HISTORY_MAX + 19)


def test_threads_bucket_is_bounded():
    for i in range(htc._THREADS_MAX + 30):
        htc._append_history("t%04d" % i, "q", "a")
    assert len(htc._THREADS) <= htc._THREADS_MAX


# --------------------------------------------------------------------------- 多模态入参
def test_content_accepts_string_dict_and_parts():
    assert htc._content("hi") == "hi"
    parts = htc._content({"text": "看这张图", "image_refs": ["http://x/y.jpg"]})
    assert parts[0]["type"] == "text" and parts[1]["image_url"]["url"] == "http://x/y.jpg"
    raw = [{"type": "text", "text": "a"}]
    assert htc._content(raw) is raw


def test_multimodal_history_stores_text_only():
    """图不进 history：否则第二轮起每轮都重放大图，迟早撞上游 413。"""
    parts = [{"type": "text", "text": "这张图里有什么"},
             {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,AAAA"}}]
    assert htc._preview(parts) == "这张图里有什么 [image]"
    htc._append_history("t_prev", htc._preview(parts), "有只鞋")
    stored = htc._thread_messages("t_prev")
    assert "base64" not in json.dumps(stored)


def test_empty_multimodal_prompt_raises():
    with pytest.raises(htc.HermesTaskError):
        htc._content({"image_refs": []})


# --------------------------------------------------------------------------- 错误不被吞
def test_gateway_error_in_200_body_is_detected():
    assert "no access" in htc._gateway_error_from_body(
        {"choices": [{"message": {"content": "HTTP 403: no access"}, "finish_reason": "error"}]})
    assert htc._gateway_error_from_body(
        {"hermes": {"failed": True, "error": "provider down"}}) == "provider down"
    assert htc._gateway_error_from_body({"choices": [{"message": {"content": "连通"}}]}) == ""


def test_stream_error_chunk_is_detected():
    assert htc._stream_error_from_data({"error": {"message": "boom"}}) == "boom"
    assert htc._stream_error_from_data({"choices": [{"delta": {"content": "x"}}]}) == ""


# --------------------------------------------------------------------------- 契约形状
def test_submit_and_wait_shape_stable(monkeypatch):
    """对上契约（submit dict / wait 三元组）不能因为加形态而变形。"""
    monkeypatch.setattr(htc, "HERMES_API_BASES_RAW", BASE)
    monkeypatch.setattr(htc, "_run_chat", lambda *a, **kw: None)
    monkeypatch.setattr(htc, "resolve_mode", lambda base, refresh=False: "gateway")
    sub = htc.submit_task("ping", user_id="u1")
    for key in ("task_id", "agent_id", "session_id", "engine", "base", "mode"):
        assert key in sub, key
    assert sub["engine"] == "hermes" and sub["mode"] == "gateway"
    assert htc.wait_task(sub["task_id"], total_timeout=1, poll_interval=0.2)[:3] is not None


def test_engine_snapshot_reports_mode_and_auth(monkeypatch):
    monkeypatch.setattr(htc, "HERMES_API_BASES_RAW", BASE)
    htc._MODE_CACHE[BASE] = "gateway"
    snap = htc.engine_snapshot()
    assert snap["modes"][BASE] == "gateway"
    assert snap["auth"] in ("bearer", "none")
    assert snap["profile"] == "hermes-agent"


def test_orchestrator_labels_engine_with_mode():
    """agent_trace 里要能看出这轮走的是网关还是三段式。"""
    import inspect

    from app.agent import orchestrator

    src = inspect.getsource(orchestrator._run_hermes)
    assert "engine_tag" in src and 'hermes-%s' in src


def test_skill_manifest_documents_both_contracts():
    from app.agent.tools import hermes_skill_manifest

    contract = hermes_skill_manifest()["engine_contract"]
    assert "/v1/chat/completions" in contract and "session/new" in contract


def test_hermes_prompt_carries_reachable_api_base():
    """提示词必须带上**智能体可达**的业务 API 基址。

    踩过的坑（153）：提示词只给工具名，智能体自己猜 `127.0.0.1:8080`。
    Hermes 在 bridge 网络、spectra-app 是 host 网络 —— 那个回环是容器自己的
    命名空间，curl 恒 (7) 连接失败，整轮预算耗在排查端口上，一个工具都没调到。
    """
    import inspect

    from app.agent.orchestrator import HERMES_PROMPT_TPL, hermes_api_base

    assert "{api_base}" in HERMES_PROMPT_TPL, "基址必须模板化（可覆盖），不能只写在注释里"
    base = hermes_api_base()
    assert base.startswith("http://")
    assert "127.0.0.1" not in base and "localhost" not in base, \
        "默认值不能是容器内不可达的回环地址"
    src = inspect.getsource(hermes_api_base)
    assert "HERMES_API_BASE_PUBLIC" in src


def test_hermes_prompt_template_formats_without_keyerror():
    from app.agent.orchestrator import HERMES_PROMPT_TPL, hermes_api_base

    out = HERMES_PROMPT_TPL.format(
        element_id="e_1", category="标识", brand="NIKE", conf=0.51, score=0.07,
        sim=0.94, geo=0.07, matches=3, round_no=1, budget=3,
        tools="image_search, crop_element", api_base=hermes_api_base())
    assert "/agent/tools/<工具名>" in out
    assert "e_1" in out
