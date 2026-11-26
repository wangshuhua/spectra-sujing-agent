"""四条可演示推理（§5.3）—— 图谱唯一价值 = **复用**。

每条推理都提供两份实现：
  · Cypher（真连 Neo4j/OpenSPG 时走这条，见 graph_schema.REASONING_QUERIES）
  · Python（mock 图 / 图库不可达时走这条，保证演示与离线兜底都能出结果）
这样"图库挂了主链路就断"的情况不会出现（R9 全离线兜底）。
"""
from __future__ import annotations

import logging
from typing import Dict, List, Optional

from core.schema.graph_schema import REASONING_QUERIES
from core.storage import graph_gateway, neo4j_gateway

logger = logging.getLogger(__name__)

REASONING_NAMES = list(REASONING_QUERIES)


def run(name: str, element_id: str = "", **params) -> List[dict]:
    if name not in REASONING_QUERIES:
        raise KeyError(f"未知推理 {name}，可选：{REASONING_NAMES}")
    ng = neo4j_gateway()
    if ng.enabled:
        rows = ng.reasoning(name, element_id=element_id, **params)
        if rows:
            return rows
    return _PY_IMPL[name](element_id=element_id, **params)


# ---------------------------------------------------------------- Python 兜底
def _cross_batch_same_origin(element_id: str, **_) -> List[dict]:
    g = graph_gateway()
    out = []
    for nb in g.neighbors("Element", element_id, "SAME_ORIGIN", direction="any"):
        node = g.get_node("Element", nb["id"]) or {}
        if node and node.get("batch_id"):
            out.append({"element_id": nb["id"], "batch_id": node.get("batch_id"),
                        "object_key": node.get("object_key"), "risk_level": node.get("risk_level"),
                        "same_origin": True})
    return out


def _license_gap(element_id: str, **_) -> List[dict]:
    g = graph_gateway()
    out = []
    for src_edge in g.neighbors("Element", element_id, "FROM_SOURCE", direction="out"):
        for lic_edge in g.neighbors("Source", src_edge["id"], "RESTRICTED_BY", direction="out"):
            lic = g.get_node("License", lic_edge["id"]) or {}
            gaps = g.neighbors("License", lic_edge["id"], "LICENSE_GAP", direction="out")
            out.append({"source_key": src_edge["id"], "license_type": lic.get("license_type"),
                        "scope": lic.get("scope"),
                        "uncovered_scope": [gp["id"] for gp in gaps]})
    return out


def _watermark_third_party(element_id: str, **_) -> List[dict]:
    g = graph_gateway()
    out = []
    for src_edge in g.neighbors("Element", element_id, "FROM_SOURCE", direction="out"):
        src = g.get_node("Source", src_edge["id"]) or {}
        el = g.get_node("Element", element_id) or {}
        if el.get("category") == "水印文字" and src.get("domain_type") == "copyright_stock":
            out.append({"element_id": element_id, "source_url": src.get("source_url"),
                        "library_id": src.get("library_id"),
                        "note": "水印残留即第三方证据（无需外部反查接口，R1）"})
    return out


def _precedents(element_id: str, category: str = "", **_) -> List[dict]:
    g = graph_gateway()
    out = []
    for j_edge in g.neighbors("Element", element_id, "JUDGED_AS", direction="out"):
        j = g.get_node("Judgment", j_edge["id"]) or {}
        if j.get("action") in ("false_positive", "missed"):
            out.append({"element_id": element_id, "category": category,
                        "action": j.get("action"), "rationale": j.get("rationale"),
                        "reviewer": j.get("reviewer")})
    return out


_PY_IMPL = {
    "跨批次同源": _cross_batch_same_origin,
    "许可范围缺口": _license_gap,
    "水印残留即第三方证据": _watermark_third_party,
    "改判回写为判例": _precedents,
}
