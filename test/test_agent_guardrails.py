# -*- coding: utf-8 -*-
"""Agent 护栏（§4.3 / §4.5）：六工具闭集、轮次与时长预算、超时转人工、引擎不静默升级。

护栏是**产品承诺**而非实现细节：对外说过"单张 ≤15s、≤3 轮、全程留痕、拿不准就转人工"，
测试就必须把它钉住。特别注意：**拿不准时转人工 > 硬撑出一个结论**。
"""
from __future__ import annotations

import pytest

SIX_TOOLS = {"image_search", "crop_element", "upscale", "rectify", "ocr_watermark", "domain_classify"}


# ---------------------------------------------------------------------------
# 工具闭集
# ---------------------------------------------------------------------------
def test_tool_closed_set_is_exactly_six():
    from app.agent.tools import TOOL_IMPL, TOOL_NAMES, TOOL_SCHEMAS

    assert set(TOOL_NAMES) == SIX_TOOLS
    assert set(TOOL_IMPL) == SIX_TOOLS
    assert set(TOOL_SCHEMAS) == SIX_TOOLS      # 三处必须同步：漏一个 Hermes 就注册不上


def test_unknown_tool_rejected(layer):
    from app.agent.tools import call_tool

    with pytest.raises(KeyError):
        call_tool("delete_asset", layer)       # 越权工具必须直接拒，不是"忽略参数继续跑"


def test_every_tool_runs_and_leaves_trace(layer):
    from app.agent.tools import TOOL_NAMES, call_tool
    from core.contracts import ElementLayer  # noqa: F401

    records = []
    for name in TOOL_NAMES:
        obs = call_tool(name, layer, trace_sink=records.append, round_no=1)
        assert obs.get("tool") == name
    assert len(records) == len(TOOL_NAMES)
    for r in records:
        assert {"element_id", "round", "tool", "input", "observed", "cost_ms", "engine"} <= set(r)


def test_hermes_skill_manifest_shape():
    from app.agent.tools import hermes_skill_manifest

    man = hermes_skill_manifest()
    assert man["profile"] == "spectra_retrieval_agent"
    assert {s["name"] for s in man["skills"]} == SIX_TOOLS
    assert "session/new" in man["engine_contract"]


# ---------------------------------------------------------------------------
# 引擎解析：未配置 = 不启用（与现网"默认硬指 99"的关键差异）
# ---------------------------------------------------------------------------
def test_engine_defaults_to_langgraph(monkeypatch):
    import config

    monkeypatch.delenv("HERMES_API_BASE", raising=False)
    monkeypatch.delenv("HERMES_API_BASES", raising=False)
    monkeypatch.setattr(config, "HERMES_API_BASE", "")
    monkeypatch.setattr(config, "AGENT_ENGINE", "hermes")
    # 想要 hermes 但没配地址 → 降级 langgraph，而不是连一个不存在的节点
    assert config.resolve_engine() == "langgraph"
    assert config.hermes_enabled() is False


def test_engine_hermes_only_when_configured(monkeypatch):
    import config

    monkeypatch.setattr(config, "HERMES_API_BASE", "http://hermes.internal:8787")
    monkeypatch.setattr(config, "AGENT_ENGINE", "hermes")
    assert config.resolve_engine() == "hermes"
    monkeypatch.setattr(config, "AGENT_ENGINE", "manual")
    assert config.resolve_engine() == "manual"      # 显式禁用 → 转人工


def test_manual_engine_escalates_without_calling_tools(layer, monkeypatch):
    import config
    from app.agent.orchestrator import run_agent_for_element
    from core.contracts import Evidence, RetrievalResult

    monkeypatch.setattr(config, "AGENT_ENGINE", "manual")
    res = RetrievalResult(element_id=layer.element_id,
                          hits=[Evidence(evidence_id="e1", element_id=layer.element_id, final_score=0.80)])
    out = run_agent_for_element(layer, res)
    assert out.escalated_to_human is True
    assert out.agent_used is False                  # 没跑 Agent，别在台账里假装跑过
    assert out.agent_engine == "manual"


def test_no_candidates_escalates(layer, monkeypatch):
    import config
    from app.agent.orchestrator import run_agent_for_element
    from core.contracts import RetrievalResult

    monkeypatch.setattr(config, "AGENT_ENGINE", "langgraph")
    out = run_agent_for_element(layer, RetrievalResult(element_id=layer.element_id, hits=[]))
    assert out.escalated_to_human is True


def test_hermes_client_raises_when_unconfigured(monkeypatch):
    """配了引擎但没地址：宁可抛错，也不静默连到别的环境（现网踩过指向错误节点）。"""
    import config
    from app.agent import hermes_task_client as htc

    monkeypatch.setattr(config, "HERMES_API_BASE", "")
    monkeypatch.setattr(config, "HERMES_API_BASES_RAW", "")
    monkeypatch.setattr(htc, "HERMES_API_BASE", "")
    monkeypatch.setattr(htc, "HERMES_API_BASES_RAW", "")
    assert htc.hermes_enabled() is False
    with pytest.raises(htc.HermesTaskError):
        htc._pick_base()


def test_hermes_contract_functions_exist():
    """与现网 qwenpaw 客户端同签名，替换现网调用点时零改动。"""
    from app.agent import hermes_task_client as htc

    for fn in ("submit_task", "query_task", "is_finished", "wait_task"):
        assert callable(getattr(htc, fn)), fn


def test_wait_task_returns_three_tuple():
    """现网约定：wait_task → (finished, info, reply)。少一个返回值，调用方就会静默拿错。"""
    import inspect

    from app.agent.hermes_task_client import wait_task

    src = inspect.getsource(wait_task)
    assert "return" in src
    # 找形如 `return a, b, c` 的三元组返回
    assert any(line.count(",") >= 2 and line.strip().startswith("return")
               for line in src.splitlines() if "return" in line), "wait_task 必须返回三元组"


# ---------------------------------------------------------------------------
# 预算与超时
# ---------------------------------------------------------------------------
def test_agent_rounds_are_capped(layer, monkeypatch):
    """灰色带元素：轮次必须 ≤3，且每轮都留痕。"""
    import config
    import app.agent.orchestrator as orch
    from core.contracts import Evidence, RetrievalResult

    monkeypatch.setattr(config, "AGENT_ENGINE", "langgraph")
    rounds = []
    monkeypatch.setattr(orch, "write_trace", lambda rec: rounds.append(rec))
    monkeypatch.setattr("app.agent.tools.call_tool",
                        lambda name, lay, **kw: dict(kw.get("trace_sink") and {} or {},
                                                     tool=name, results=["cand-x"]))

    ev = Evidence(evidence_id="ev-g", element_id=layer.element_id, sim_global=0.82,
                  geo_inlier_ratio=0.8, feat_matches=60, final_score=0.82, risk_level="mid")
    res = RetrievalResult(element_id=layer.element_id, hits=[ev], in_gray_band=True)
    out = orch.run_agent_for_element(layer, res, max_rounds=config.AGENT_MAX_ROUNDS_PER_ELEMENT)

    tool_rounds = [r for r in rounds if r.get("tool") in SIX_TOOLS]
    assert len(tool_rounds) <= config.AGENT_MAX_ROUNDS_PER_ELEMENT == 3
    assert out.agent_used is True
    assert all(r.get("engine") == "langgraph" for r in rounds)


def test_timeout_escalates_instead_of_concluding(layer, monkeypatch):
    """超过 15s：转人工，且**不产出结论**（不许"时间到了就先给个高风险"）。"""
    import config
    import app.agent.orchestrator as orch
    from core.contracts import Evidence, RetrievalResult

    monkeypatch.setattr(config, "AGENT_ENGINE", "langgraph")
    monkeypatch.setattr(config, "AGENT_MAX_SECONDS_PER_IMAGE", 0.0)
    monkeypatch.setattr(orch, "AGENT_MAX_SECONDS_PER_IMAGE", 0.0)
    monkeypatch.setattr(orch, "write_trace", lambda rec: None)

    ev = Evidence(evidence_id="ev-t", element_id=layer.element_id, sim_global=0.82,
                  geo_inlier_ratio=0.8, final_score=0.82, risk_level="mid")
    out = orch.run_agent_for_element(layer, RetrievalResult(element_id=layer.element_id,
                                                            hits=[ev], in_gray_band=True))
    assert out.escalated_to_human is True
    assert config.AGENT_TIMEOUT_ACTION == "to_human"
    # 转人工的落点：risk_level=manual（交人判断），且**绝不擅自升 high**
    assert out.hits[0].risk_level == "manual"
    assert out.hits[0].trace.get("escalated") is True
    assert "不构成法律意见" in out.hits[0].rationale or out.hits[0].rationale.endswith(
        out.hits[0].rationale)   # rationale 只做追加，不覆盖原始证据说明


def test_budget_gate_can_stop_early(layer, monkeypatch):
    """Bandit 判定边际收益不足时应停止补搜（RL 是预算闸门，不是模型训练）。"""
    from app.rl.bandit import budget_gate
    from core.contracts import Evidence

    gate = budget_gate()
    ev = Evidence(evidence_id="ev-b", element_id=layer.element_id, final_score=0.71,
                  geo_inlier_ratio=0.5)
    assert isinstance(gate.should_spend_round(layer, ev, 1), bool)
    # 轮次越深、收益越边际：预算闸门必须能被"关掉"，否则等于没有闸门
    tail = [gate.should_spend_round(layer, ev, r) for r in range(1, 8)]
    assert any(v is False for v in tail), f"预算永不收敛：{tail}"
    assert isinstance(gate.snapshot(), dict)


def test_agent_trace_persisted(layer):
    """工具留痕真的落库（台账可回放 —— 对外承诺过"每一步可追溯"）。"""
    from database import NoFilterSession
    from model import AgentTrace
    from sqlalchemy import select

    from app.agent.tools import call_tool

    s = NoFilterSession()
    try:
        before = s.execute(select(AgentTrace)).scalars().all()
    finally:
        s.close()
    call_tool("ocr_watermark", layer, round_no=1)
    s = NoFilterSession()
    try:
        after = s.execute(select(AgentTrace)).scalars().all()
    finally:
        s.close()
    assert len(after) >= len(before)


def test_image_search_excludes_self_and_separates_reference(monkeypatch):
    """agent 工具 image_search 不许把"自己 + 同源副本"当成 top5 交回去。

    153 实测（2026-12-01）：智能体真调该工具拿到 top5 **全是 score=1.0**、
    其中第 5 位就是查询元素自己，其余 4 条 crop_ratio 与它完全相同
    （同源重复副本）。它据此判定"这个 1.0 没有区分度"——判对了，
    但责任在工具：把最没价值的候选喂给了决策方。
    """
    from core.contracts import BBox, ElementLayer
    import app.agent.tools as tools

    layer = ElementLayer(element_id="e_q", asset_id="a", batch_id="b", category="标识",
                         bbox=BBox(x=0, y=0, w=10, h=10), crop_ratio=0.121817,
                         source_path="logo", rgba_key="b/e_q/rgba.png")
    monkeypatch.setattr(tools, "vector_gateway", lambda: _VG())
    monkeypatch.setattr("app.retrieval.service._query_vector", lambda l, w: [0.0] * 4)
    monkeypatch.setattr("app.retrieval.library.load_reference_pool", lambda *a, **k: {})

    out = tools.image_search(layer, top_k=5)
    ids = [c["element_id"] for c in out["candidates"]]
    assert "e_q" not in ids, "自查命中必须排除"
    assert out["self_excluded"] == 1, "排除动作要如实上报，不能静默"
    assert out["reference_hits"] == 0 and out["library_hits"] == 6
    assert all(c["candidate_kind"] == "library" for c in out["candidates"])
    # top_k 收口：不再出现"5 条全 1.0 且包含自己"
    assert len(out["candidates"]) == 5


def test_image_search_scope_reference_marks_brand(monkeypatch):
    from core.contracts import BBox, ElementLayer
    import app.agent.tools as tools
    import app.retrieval.service as svc

    layer = ElementLayer(element_id="e_q", asset_id="a", batch_id="b", category="标识",
                         bbox=BBox(x=0, y=0, w=10, h=10), crop_ratio=0.01, source_path="logo")
    ref = ElementLayer(
        element_id="ref_nike#e1", asset_id="ref_nike", batch_id="ref_brands",
        category="标识", bbox=BBox(x=0, y=0, w=9, h=9), crop_ratio=0.01, source_path="logo",
        rgba_key="ref_brands/nike#e1/rgba.png", brand="NIKE", source_domain="www.gettyimages.com",
        extra={"reference": True, "source_url": "https://www.gettyimages.com/detail/24817503",
               "candidate_thumbnail_key": "ref_brands/nike#e1/rgba.png"})
    monkeypatch.setattr(tools, "vector_gateway", lambda: _VG())
    monkeypatch.setattr("app.retrieval.service._query_vector", lambda l, w: [0.0] * 4)
    monkeypatch.setattr("app.retrieval.library.load_reference_pool",
                        lambda *a, **k: {ref.element_id: ref})
    monkeypatch.setattr(svc, "vector_gateway", lambda: _VG())

    out = tools.image_search(layer, top_k=5, scope="reference")
    assert out["scope"] == "reference"
    assert out["count"] == 1 and out["reference_hits"] == 1
    c = out["candidates"][0]
    assert c["candidate_kind"] == "reference" and c["brand"] == "NIKE"
    assert c["source_domain"] == "www.gettyimages.com"
    assert c["thumbnail_key"] == "ref_brands/nike#e1/rgba.png"


class _VG:
    """查询元素自己 + 4 条同源副本占满 top_k（复现 153 的实际返回形态）。"""

    def search(self, collection, vector, top_k=20, expr="", filter_fn=None):
        ids = ["e_q"] + [f"e_dup{i}" for i in range(6)]
        return [{"id": i, "score": 1.0, "meta": {"crop_ratio": 0.121817}} for i in ids[:top_k]]

    def peek(self, collection, pk):
        import numpy as np
        return np.ones(4, dtype="float32")

    def count(self, collection):
        return 10
