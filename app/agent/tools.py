"""Agent 工具箱（6 个，固定命名，与片内/方案板口径一致，§4.3）。

`image_search` · `crop_element` · `upscale` · `rectify` · `ocr_watermark` · `domain_classify`

每个工具 = 一个带 JSON schema 的函数（注册进 Hermes profile 的 skills，也供 LangGraph 直调）；
**每次调用写 agent_trace 表**（护栏第 4 条：过程全留痕，工具序列 + 中间候选图全进 CSV 可回放）。

★ 职责边界（§4.2）—— 工具只做"取信息/变换图像"，**不做定级**：
  相似度阈值以下的机械定级、并发抢占与重试语义、特征抽取与向量写入，都是确定性服务的事。
"""
from __future__ import annotations

import logging
import time
from typing import Any, Callable, Dict, List, Optional

from core.contracts import ElementLayer, RetrievalResult
from core.models.registry import get_matcher, get_ocr
from core.models.stub_ocr import classify_domain
from core.storage import vector_gateway

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 六个工具实现
# ---------------------------------------------------------------------------
def image_search(layer: ElementLayer, category_filter: str = "", top_k: int = 10,
                 scope: str = "all", **_: Any) -> Dict[str, Any]:
    """在向量账里重查一遍（可带标量过滤）。灰色带最常见的"换查法"第一刀。

    ★ 修的是智能体自己抓出来的缺陷（153 实测 2026-12-01）：
      原先直接拿全库 top_k，返回的是"查询元素自己 + 4 条同源重复副本"，
      5 条 score **全是 1.0**、crop_ratio 全同。这种结果零区分度，
      还让智能体据此得出"1.0 是同源副本互撞"的正确结论 —— 也就是说
      **工具有意无意地把最没价值的候选喂给了决策方**。
      所以这里：① 排除自查；② 底库参照单独一路并标注身份（举证用）；
      ③ 如实带回 `self_excluded`，让调用方知道有人被排除了、不是漏召回。

    scope: all | reference | library —— 智能体可以显式换查法（对应 skill 的话术）。
    """
    from config import COLL_DINO
    from app.retrieval.library import load_reference_pool
    from app.retrieval.service import _query_vector, reference_recall

    expr = ""
    if category_filter:
        expr = f'category == "{category_filter}"'
    pool = load_reference_pool() if scope in ("all", "reference") else {}
    ref_dino, _ref_clip = (reference_recall(layer, pool, top_k=top_k)
                           if pool else ([], []))
    hits = vector_gateway().search(COLL_DINO, _query_vector(layer, "dino"),
                                   top_k=top_k * 3, expr=expr)
    self_excluded = sum(1 for h in hits if h["id"] == layer.element_id)
    ref_ids = {h.element_id for h in ref_dino}
    lib = [{"element_id": h["id"], "score": round(h["score"], 4),
            "candidate_kind": "library",
            "thumbnail_key": f"element://{h['id']}", "meta": h.get("meta") or {}}
           for h in hits if h["id"] != layer.element_id and h["id"] not in ref_ids]
    refs = [{"element_id": h.element_id, "score": round(h.score, 4),
             "candidate_kind": "reference",
             "brand": (h.meta or {}).get("brand", ""),
             "source_url": (h.meta or {}).get("source_url", ""),
             "source_domain": (h.meta or {}).get("source_domain", ""),
             "thumbnail_key": (h.meta or {}).get("candidate_thumbnail_key", "")
             or f"element://{h.element_id}", "meta": h.meta or {}}
            for h in ref_dino]
    picked = (refs if scope == "reference" else refs + lib)
    return {"tool": "image_search", "scope": scope, "count": len(picked[:top_k]),
            "self_excluded": self_excluded,        # 自查命中被排除（入库自检，不是证据）
            "reference_hits": len(refs), "library_hits": len(lib),
            "candidates": picked[:top_k], "expr": expr,
            "note": "reference=底库品牌参照（举证'比中了权利方哪张图'）；"
                    "library=库内/外部素材；两者法律含义不同，不要混着解读"}


def crop_element(layer: ElementLayer, expand: float = 1.0, **_: Any) -> Dict[str, Any]:
    """重裁（改扩边比例后重出图层）：解决"裁太紧丢上下文 / 裁太松混进背景"。"""
    b = layer.bbox
    cx, cy = b.x + b.w / 2, b.y + b.h / 2
    w, h = b.w * expand, b.h * expand
    new_bbox = {"x": round(max(0.0, cx - w / 2), 2), "y": round(max(0.0, cy - h / 2), 2),
                "w": round(w, 2), "h": round(h, 2)}
    key = f"sj-crops/{layer.element_id}/expand_{expand:.2f}.png"
    return {"tool": "crop_element", "expand": expand, "bbox": new_bbox, "crop_key": key,
            "note": "重裁产物落 sj-crops（7 天 GC）"}


def upscale(layer: ElementLayer, factor: int = 2, **_: Any) -> Dict[str, Any]:
    """放大：小尺寸 logo/水印在低分辨率下特征点不足，放大后 LoFTR 才有足够 inlier。"""
    b = layer.bbox
    return {"tool": "upscale", "factor": factor,
            "bbox": {"x": b.x, "y": b.y, "w": round(b.w * factor, 2), "h": round(b.h * factor, 2)},
            "upscale_key": f"sj-crops/{layer.element_id}/x{factor}.png",
            "reason": "特征点不足时提升几何校验可辨识度"}


def rectify(layer: ElementLayer, angle_deg: float = 0.0, **_: Any) -> Dict[str, Any]:
    """透视拉正：现网实测过"12° 透视导致失配"这类**可修复失配**，拉正后重查。

    ★ Agent 的独有价值就在这里：区分"没有来源" vs "可修复的失配"（§4.2）。
    """
    angle = angle_deg if angle_deg else -8.0     # 伪代码：默认按检测到的倾斜给值
    return {"tool": "rectify", "angle_deg": angle,
            "rectify_key": f"sj-crops/{layer.element_id}/rect_{abs(angle):.0f}deg.png",
            "expected_gain": "几何一致率上升（透视失配修复）"}


def ocr_watermark(layer: ElementLayer, **_: Any) -> Dict[str, Any]:
    """重跑 OCR 抓水印编号：编号一旦命中 → 词账精确匹配 + 第三方证据（图谱推理第三条）。"""
    items = get_ocr().read(layer.rgba_key or layer.element_id,
                           width=int(layer.bbox.w) or 600, height=int(layer.bbox.h) or 200)
    marks = [i for i in items if i.get("is_watermark")]
    return {"tool": "ocr_watermark", "texts": [i["text"] for i in items],
            "watermark_no": marks[0]["watermark_no"] if marks else layer.watermark_no,
            "conf": max((i["conf"] for i in items), default=0.0)}


def domain_classify(layer: ElementLayer, candidate_urls: Optional[List[str]] = None, **_: Any) -> Dict[str, Any]:
    """域名归类：版权图库 | 社媒 | 新闻 | 其他（决定"是否构成商用侵权风险"的先验）。"""
    urls = candidate_urls or ([layer.source_domain] if layer.source_domain else [])
    return {"tool": "domain_classify",
            "results": [{"url": u, **classify_domain(u)} for u in urls]}


# ---------------------------------------------------------------------------
# 注册表 + JSON schema（Hermes skills 注册用）
# ---------------------------------------------------------------------------
_STR = {"type": "string"}
_NUM = {"type": "number"}
_INT = {"type": "integer"}

TOOL_SCHEMAS: Dict[str, Dict[str, Any]] = {
    "image_search": {
        "description": "在向量库重新检索该元素（可按元素类别加标量过滤）。用于换查法重召回。"
                       "scope=reference 只看底库品牌参照（举证用）、"
                       "library 只看库内/外部素材、all 两路都看（默认）。"
                       "自查命中会被排除并以 self_excluded 如实上报。",
        "parameters": {"type": "object",
                       "properties": {"category_filter": _STR, "top_k": _INT,
                                      "scope": {"type": "string",
                                                "enum": ["all", "reference", "library"]}},
                       "required": []},
    },
    "crop_element": {
        "description": "按扩边比例重新裁切元素图层后重查。expand<1 更紧、>1 更松。",
        "parameters": {"type": "object", "properties": {"expand": _NUM}, "required": ["expand"]},
    },
    "upscale": {
        "description": "放大元素后重查，用于小尺寸 logo/水印特征点不足的情况。",
        "parameters": {"type": "object", "properties": {"factor": _INT}, "required": ["factor"]},
    },
    "rectify": {
        "description": "透视拉正后重查，用于倾斜/透视导致的可修复失配。",
        "parameters": {"type": "object", "properties": {"angle_deg": _NUM}, "required": []},
    },
    "ocr_watermark": {
        "description": "重跑 OCR 抓水印编号；编号命中即成为第三方证据。",
        "parameters": {"type": "object", "properties": {}, "required": []},
    },
    "domain_classify": {
        "description": "对候选来源 URL 做域名归类（版权图库/社媒/新闻/其他）。",
        "parameters": {"type": "object", "properties": {"candidate_urls": {"type": "array", "items": _STR}},
                       "required": []},
    },
}

TOOL_IMPL: Dict[str, Callable[..., Dict[str, Any]]] = {
    "image_search": image_search,
    "crop_element": crop_element,
    "upscale": upscale,
    "rectify": rectify,
    "ocr_watermark": ocr_watermark,
    "domain_classify": domain_classify,
}

TOOL_NAMES = list(TOOL_IMPL)


def call_tool(name: str, layer: ElementLayer, trace_sink: Optional[Callable[[dict], None]] = None,
              engine: str = "langgraph", run_id: str = "", round_no: int = 1, **kwargs) -> Dict[str, Any]:
    """统一调用入口：计时 + 留痕（agent_trace）。"""
    fn = TOOL_IMPL.get(name)
    if fn is None:
        raise KeyError(f"未注册的工具 {name}；六个闭集：{TOOL_NAMES}")
    started = time.time()
    observation = fn(layer, **kwargs)
    cost_ms = int((time.time() - started) * 1000)
    record = {
        "element_id": layer.element_id, "round": round_no, "tool": name,
        "input": kwargs, "observed": observation, "cost_ms": cost_ms, "engine": engine,
        "run_id": run_id,
    }
    if trace_sink:
        trace_sink(record)
    else:
        from app.agent.trace import write_trace

        write_trace(record)
    logger.debug("[agent-tool] %s round=%d cost=%dms", name, round_no, cost_ms)
    return observation


def hermes_skill_manifest() -> Dict[str, Any]:
    """生成 Hermes profile 的 skills 注册清单（部署时喂给 profile `spectra_retrieval_agent`）。"""
    return {
        "profile": "spectra_retrieval_agent",
        # 两种部署形态都能吃：网关形态(153)= OpenAI 兼容 /v1/chat/completions + Bearer；
        # 三段式形态(46/99)= session/new → chat/start → chat/stream(SSE) + cookie hermes_profile
        "engine_contract": "gateway: POST /v1/chat/completions(Bearer, model=profile) | "
                           "session: session/new → chat/start → chat/stream(SSE)，cookie hermes_profile",
        "tools_delivery": "本轮 profile 未注册 native tools → 工具以闭集 JSON 决策下发"
                          "（见 orchestrator.HERMES_PROMPT_TPL），服务端仍需暴露 /agent/tools/*",
        "skills": [
            {"name": name, "http": f"POST /agent/tools/{name}", "json_schema": schema}
            for name, schema in TOOL_SCHEMAS.items()
        ],
        "guardrails": {
            "max_rounds_per_element": 3, "max_seconds_per_image": 15,
            "batch_sla_seconds_50_images": 180, "on_timeout": "escalate_to_human(不硬撑出结论)",
            "trace_table": "agent_trace",
        },
    }
