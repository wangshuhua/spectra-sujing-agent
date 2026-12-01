"""灰色带元素的 Agent 编排（§4.2 / §4.4 三级运行时）。

```
默认   LangGraph / 直跑 Python —— 决策树 + 预算控制器，确定性、无外部依赖、可单测
可选 A Hermes profile         —— 需要开放式归因与多轮工具编排时启用，SSE 留痕
禁用   网关不可用 / 离线        —— 灰色带元素直接标"转人工复核"，主链路不断
```

★ 四条护栏（与方案板 b5、D1 深色面板三处口径必须一致）：
  · 每元素 ≤3 轮
  · 单张 ≤15s，超时**降级为转人工，不硬撑出结论**
  · 50 张 ≤3min（批量 SLA，由 app/queue 侧控制）
  · 过程全留痕（agent_trace，工具序列 + 中间候选图全进 CSV 可回放）

决策树（LangGraph 路线的节点序列）：
    gray_entry → 预算门控(RL bandit) → [crop|upscale|rectify|ocr|search|domain] → 重打分
                 ↘ 预算耗尽 / 超时 → escalate_to_human
"""
from __future__ import annotations

import json
import logging
import time
from typing import Any, Dict, List, Optional

from config import (
    AGENT_MAX_ROUNDS_PER_ELEMENT,
    AGENT_MAX_SECONDS_PER_IMAGE,
    AGENT_TIMEOUT_ACTION,
    resolve_engine,
)
from core.contracts import ElementLayer, Evidence, RetrievalResult
from app.agent.tools import TOOL_NAMES, call_tool
from app.agent.trace import write_trace
from utils import generate_id

logger = logging.getLogger(__name__)

# 决策树：从灰色带出发，按"信息增益"排序的换查法
_POLICY: List[tuple] = [
    ("crop_element", {"expand": 1.25}, "先放宽扩边，找回被裁掉的上下文"),
    ("upscale", {"factor": 2}, "小元素放大，补足特征点"),
    ("rectify", {"angle_deg": -8.0}, "拉正透视（现网实测：12° 倾斜导致失配）"),
    ("ocr_watermark", {}, "重抓水印编号 → 词账精确匹配"),
    ("domain_classify", {}, "候选来源域名归类，判定商用风险先验"),
    ("image_search", {"top_k": 20}, "放宽 top_k 重召回"),
]


def run_agent_for_element(layer: ElementLayer, result: RetrievalResult,
                          seed_pool: Optional[Dict[str, ElementLayer]] = None,
                          max_rounds: Optional[int] = None,
                          run_id: str = "") -> RetrievalResult:
    engine = resolve_engine()
    result.agent_engine = engine
    if engine == "manual":
        return _escalate(layer, result, reason="Agent 引擎禁用（离线/网关不可达）→ 转人工复核")

    budget = max_rounds or AGENT_MAX_ROUNDS_PER_ELEMENT
    started = time.time()
    try:
        if engine == "hermes":
            return _run_hermes(layer, result, budget, started, run_id)
        return _run_langgraph(layer, result, seed_pool or {}, budget, started, run_id)
    except Exception as exc:
        logger.exception("[agent] 编排异常（元素转人工，不影响主链路）：%s", exc)
        return _escalate(layer, result, reason=f"Agent 异常转人工：{exc}")


# ---------------------------------------------------------------------------
# 路线 1：LangGraph（默认）
# ---------------------------------------------------------------------------
def _run_langgraph(layer: ElementLayer, result: RetrievalResult, seed_pool: Dict[str, ElementLayer],
                   budget: int, started: float, run_id: str) -> RetrievalResult:
    from app.retrieval.service import (
        classify_risk, fusion_score, is_gray_band, verify_geometry,
    )
    from app.rl.bandit import budget_gate

    best = result.hits[0] if result.hits else None
    if best is None:
        return _escalate(layer, result, reason="无候选可查 → 转人工")

    result.agent_used = True
    policy_idx = 0
    for round_no in range(1, budget + 1):
        # 护栏 2：单张 ≤15s，超时降级转人工（**不硬撑出结论**）
        if time.time() - started > AGENT_MAX_SECONDS_PER_IMAGE:
            return _escalate(layer, result, reason=(
                f"单张耗时超过 {AGENT_MAX_SECONDS_PER_IMAGE:.0f}s 上限"
                f"（action={AGENT_TIMEOUT_ACTION}）→ 转人工，不硬撑出结论"))

        # RL 预算门控：值不值得再烧一轮补搜（§7-①）
        if not budget_gate.should_spend_round(layer, best, round_no):
            write_trace({"element_id": layer.element_id, "round": round_no, "tool": "budget_gate",
                         "input": {"round": round_no}, "observed": {"spend": False},
                         "judgement": "Bandit 判定边际收益不足，停止补搜", "engine": "langgraph",
                         "run_id": run_id})
            break

        tool_name, tool_kwargs, intent = _POLICY[policy_idx % len(_POLICY)]
        policy_idx += 1
        observed = call_tool(tool_name, layer, engine="langgraph", run_id=run_id,
                             round_no=round_no, **tool_kwargs)
        judgement = _judge(tool_name, observed)

        # 用工具产物重打分：几何/水印/域名任一改善都可能把元素推出灰色带
        geo = verify_geometry(layer, seed_pool.get(best.element_id), best.element_id)
        watermark = observed.get("watermark_no", best.watermark_hit) or best.watermark_hit
        meta_bonus = bool(observed.get("results")) or meta_bonus_hint(observed)
        new_score = fusion_score(best.sim_global * (1.0 + 0.05 * round_no), geo, meta_bonus, watermark)
        new_risk = classify_risk(new_score, geo, layer.category)
        logger.info("[agent] round=%d tool=%s score %.4f→%.4f risk %s→%s",
                    round_no, tool_name, best.final_score, new_score, best.risk_level, new_risk)
        best.final_score = new_score
        best.risk_level = new_risk
        best.geo_inlier_ratio = geo.inlier_ratio
        best.feat_matches = geo.matches
        best.watermark_hit = watermark
        best.rationale = best.rationale + f"｜Agent 第{round_no}轮 {tool_name}：{judgement}"
        best.trace.setdefault("agent_rounds", []).append(
            {"round": round_no, "tool": tool_name, "intent": intent, "judgement": judgement,
             "score_after": new_score})
        # 把最终工具序列塞进 evidence.trace（CSV 可回放）
        best.trace.setdefault("agent_engine", "langgraph")

        if not is_gray_band(new_score):
            write_trace({"element_id": layer.element_id, "round": round_no, "tool": tool_name,
                         "input": tool_kwargs, "observed": observed,
                         "judgement": f"已离开灰色带（{new_score:.3f}）→ 定级 {new_risk}",
                         "engine": "langgraph", "run_id": run_id})
            return result

    write_trace({"element_id": layer.element_id, "round": budget, "tool": "finalize",
                 "input": {}, "observed": {"final_score": best.final_score},
                 "judgement": f"预算用尽（≤{budget} 轮），维持定级 {best.risk_level}",
                 "engine": "langgraph", "run_id": run_id})
    # 护栏：预算耗尽仍在灰色带 → 转人工（不硬撑）
    if is_gray_band(best.final_score):
        return _escalate(layer, result, reason=f"{budget} 轮预算用尽仍在灰色带 → 转人工复核")
    return result


def meta_bonus_hint(observed: Dict[str, Any]) -> bool:
    return bool(observed.get("crop_key") or observed.get("upscale_key") or observed.get("rectify_key"))


def _judge(tool_name: str, observed: Dict[str, Any]) -> str:
    if tool_name == "ocr_watermark":
        no = observed.get("watermark_no") or ""
        return f"抓到水印编号 {no}" if no else "未抓到水印编号"
    if tool_name == "image_search":
        return f"重召回 {observed.get('count', 0)} 个候选"
    if tool_name == "domain_classify":
        kinds = {r.get("domain_type") for r in observed.get("results", [])}
        return f"来源域类型={','.join(sorted(k for k in kinds if k)) or '未知'}"
    if tool_name == "rectify":
        return f"拉正 {observed.get('angle_deg')}° 后重查"
    return f"{tool_name} 已执行"


# ---------------------------------------------------------------------------
# 路线 2：Hermes（可选增强）
# ---------------------------------------------------------------------------
# ★ 必须把**业务 API 的可达基址**写进提示词。
#   踩过的坑（153 实测）：只给工具名、不给地址，智能体自己猜 `127.0.0.1:8080`。
#   它在 bridge 网络里，那个回环是它自己的命名空间 → curl (7) 连接失败，
#   于是它花掉整轮预算去排查端口，一个工具都没调到（护栏倒是守住了：
#   它如实报"未取得数据"、没有编造分数）。
#   结论：跨网络形态下，地址属于任务契约的一部分，不能指望模型猜对。
HERMES_PROMPT_TPL = """你是素材版权检索助手（profile=spectra_retrieval_agent）。
当前元素落在灰色带（相似度 0.70~0.90），需要你决定**换哪种查法**把它推出手 uncertain 区间。

元素：id={element_id} 类别={category} 品牌={brand} 置信度={conf:.2f}
当前最佳候选：score={score:.4f} 相似度={sim:.4f} 几何一致率={geo:.3f} 特征匹配对数={matches}
已用轮次：{round_no}/{budget}（每元素 ≤3 轮，单张 ≤15s）
可用工具（只能选一个）：{tools}

工具调用方式（**照这个地址调，不要用 127.0.0.1**，业务 API 在宿主机网络）：
  curl -s -X POST {api_base}/agent/tools/<工具名> \
    -H 'Content-Type: application/json' \
    -d '{{"element_id":"{element_id}","engine":"hermes","params":{{...}}}}'

输出 JSON（不要多余文字）：
{{"tool":"<工具名>","args":{{...}},"judgement":"<一句话理由：这是'没有来源'还是'可修复的失配'>"}}
"""


def hermes_api_base() -> str:
    """智能体侧可达的业务 API 基址。

    默认取 docker0 网关（172.17.0.1）：Hermes 在 bridge 网络、spectra-app 在
    host 网络，容器里的 127.0.0.1 打不到宿主服务。compose 网络重建后 bridge
    网段可能变（192.168.x.1），所以留 HERMES_API_BASE_PUBLIC 覆盖位。
    """
    import os

    return (os.environ.get("HERMES_API_BASE_PUBLIC") or "http://172.17.0.1:8080").rstrip("/")


def _run_hermes(layer: ElementLayer, result: RetrievalResult, budget: int, started: float,
                run_id: str) -> RetrievalResult:
    from app.agent import hermes_task_client as htc

    best = result.hits[0] if result.hits else None
    if best is None:
        return _escalate(layer, result, reason="无候选可查 → 转人工")
    result.agent_used = True

    for round_no in range(1, budget + 1):
        if time.time() - started > AGENT_MAX_SECONDS_PER_IMAGE:
            return _escalate(layer, result, reason=(
                f"单张耗时超过 {AGENT_MAX_SECONDS_PER_IMAGE:.0f}s → 转人工（Hermes 路线同样受护栏约束）"))
        prompt = HERMES_PROMPT_TPL.format(
            element_id=layer.element_id, category=layer.category, brand=layer.brand or "未识别",
            conf=layer.conf, score=best.final_score, sim=best.sim_global,
            geo=best.geo_inlier_ratio, matches=best.feat_matches, round_no=round_no, budget=budget,
            tools=", ".join(TOOL_NAMES), api_base=hermes_api_base())
        submit = htc.submit_task(prompt, user_id=layer.element_id)
        finished, info, reply = htc.wait_task(submit["task_id"],
                                              total_timeout=AGENT_MAX_SECONDS_PER_IMAGE)
        # 台账里区分两种形态：出问题时能一眼看出连的是网关还是三段式 BFF
        engine_tag = "hermes-%s" % submit.get("mode") if submit.get("mode") else "hermes"
        decision = _parse_decision(reply) if finished and reply else {}
        tool_name = decision.get("tool") if decision.get("tool") in TOOL_NAMES else _POLICY[round_no % len(_POLICY)][0]
        args = decision.get("args") or {}
        observed = call_tool(tool_name, layer, engine=engine_tag, run_id=run_id,
                            round_no=round_no, **args)
        judgement = decision.get("judgement") or _judge(tool_name, observed)
        write_trace({"element_id": layer.element_id, "round": round_no, "tool": tool_name,
                     "input": args, "observed": observed, "judgement": judgement,
                     "engine": engine_tag, "run_id": run_id})
        best.rationale = best.rationale + f"｜Hermes 第{round_no}轮 {tool_name}：{judgement}"
        best.trace.setdefault("agent_rounds", []).append(
            {"round": round_no, "tool": tool_name, "judgement": judgement, "engine": engine_tag,
             "hermes_session_id": (info.get("result") or {}).get("hermes_session_id", ""),
             "mode": (info.get("result") or {}).get("mode", "")})
        if "可修复" in judgement:
            continue
        break
    return result


def _parse_decision(reply: str) -> Dict[str, Any]:
    """Hermes 回的是自由文本 → 容错解析出 JSON（LLM 常带 ```json 围栏）。"""
    import re

    for chunk in re.findall(r"\{.*\}", reply, flags=re.S):
        try:
            obj = json.loads(chunk)
            if isinstance(obj, dict) and obj.get("tool"):
                return obj
        except Exception:
            continue
    logger.warning("[agent] Hermes 回复无法解析为决策 JSON，回落策略树：%s", reply[:160])
    return {}


# ---------------------------------------------------------------------------
def _escalate(layer: ElementLayer, result: RetrievalResult, reason: str) -> RetrievalResult:
    """降级转人工：risk_level=manual + 留痕，**主链路不断**（§4.4 第三级）。"""
    result.escalated_to_human = True
    for ev in result.hits[:1]:
        ev.risk_level = "manual"
        ev.rationale = f"{ev.rationale}｜{reason}"
        ev.trace["escalated"] = True
    write_trace({"element_id": layer.element_id, "round": 0, "tool": "escalate_to_human",
                 "input": {}, "observed": {"reason": reason},
                 "judgement": reason, "engine": result.agent_engine or "manual"})
    logger.info("[agent] 元素 %s 转人工：%s", layer.element_id, reason)
    return result
