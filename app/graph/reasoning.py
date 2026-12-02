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
    """执行一条推理。返回空列表**只表示**判据确实不成立。

    ★ 空列表的语义被刻意收窄：图数据不完整（悬空边/缺判据字段）不再表现为空结果，
      而是抛 GraphDataError。因为"没有复用关系"是给法务看的业务结论，
      "边写坏了"是我们的工程缺陷，两者绝不能长得一样。
    """
    if name not in REASONING_QUERIES:
        raise KeyError(f"未知推理 {name}，可选：{REASONING_NAMES}")
    ng = neo4j_gateway()
    if ng.enabled:
        rows = ng.reasoning(name, element_id=element_id, **params)
        if rows:
            return rows
    return _PY_IMPL[name](element_id=element_id, **params)


class GraphDataError(RuntimeError):
    """图数据本身不完整（边在、对端节点/属性不在）。

    ★ 为什么要有这个异常：`if node and node.get("batch_id")` 这类"顺手过滤"是
      本轮踩到的最坏 bug 形态 —— 回填脚本只 upsert_edge 时会写出**悬空边**
      （边表里有记录，但 /graph/reasoning 恒返回空 rows，且不报错不告警）。
      界面据此显示"该元素无同源复用"，与"这条边不存在"完全无法区分 →
      把一个数据完整性缺陷伪装成一个业务结论。
      现在：边存在但对端不可解析 → 抛错并点名缺什么，绝不当成"没有"。
    """


def _resolve_peer(g, label: str, node_id: str, *, edge_type: str, require: str) -> dict:
    """取邻居对端节点，并强制校验判据依赖的属性真的在节点上。"""
    node = g.get_node(label, node_id)
    if node is None:
        raise GraphDataError(
            f"{edge_type} 边指向的 {label}({node_id}) 不存在 —— 悬空边。"
            f"写入方必须同时 upsert 目标节点，否则推理读不到但边表看着是有的。")
    if not node.get(require):
        raise GraphDataError(
            f"{edge_type} 边指向的 {label}({node_id}) 缺少判据字段 {require!r}"
            f"（现有键 {sorted(node)}）—— 该边无法参与推理，请补齐写入或删边。")
    return node


# ---------------------------------------------------------------- Python 兜底
def _cross_batch_same_origin(element_id: str, **_) -> List[dict]:
    g = graph_gateway()
    out = []
    for nb in g.neighbors("Element", element_id, "SAME_ORIGIN", direction="any"):
        node = _resolve_peer(g, "Element", nb["id"],
                             edge_type="SAME_ORIGIN", require="batch_id")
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
        # 这里 get_node 返回 None 不是数据缺陷：候选来源只有 URL、未必建过 Source 节点
        # （见 app/graph/writer.py 只对命中证据建点），所以按"不满足判据"处理即可。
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
        j = _resolve_peer(g, "Judgment", j_edge["id"],
                          edge_type="JUDGED_AS", require="action")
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
