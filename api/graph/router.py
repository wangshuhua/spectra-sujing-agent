# -*- coding: utf-8 -*-
"""api.graph.router —— 知识图谱：schema / 子图查看 / 四条推理 / 边表。

接口
----
  G.1 GET  /graph/schema            四节点六边定义 + 溯源字段（§5.5）
  G.2 GET  /graph/subgraph          ?element_id= → 该元素的邻域（前端画图直接用）
  G.3 GET  /graph/reasoning         四条推理的名字与 Cypher
  G.4 POST /graph/reasoning/{name}  跑一条推理（图库不可达自动走 Python 兜底）
  G.5 GET  /graph/stats             节点/边计数 + 后端水位

★ 关键纪律（R4）：图像字节**永不进图**。元素节点只带 `object_key`(MinIO) 与
  `vector_ref`(Milvus)，图里出现 base64 会把图库变成对象存储的昂贵替代品。
★ 溯源四字段（kg_task_id/kg_run_id/batch_id/element_id）在**写入时**由
  app.graph.writer 登记进 schema，禁止事后直连 Cypher 补写 —— 一旦有人
  手补，"这条边是哪次跑出来的"就再也对不上台账。
"""
import logging
from typing import List

from fastapi import APIRouter, Body, Path, Query

from api.envelope import fail_response, ok_response, require
from core.schema.graph_schema import (EDGE_TYPES, NODE_TYPES, PG_EDGE_TABLE_DDL,
                                      PROVENANCE_NODE_TYPES, REASONING_QUERIES,
                                      all_registered_props, provenance_fields)
from core.storage import graph_gateway, neo4j_gateway
from app.graph.reasoning import REASONING_NAMES, run as run_reasoning

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/graph", tags=["知识图谱"])


@router.get("/schema", summary="图 schema（四节点六边 + 溯源字段）")
async def schema():
    return ok_response({
        "nodes": {k: v for k, v in NODE_TYPES.items()},
        "primary_nodes": list(PROVENANCE_NODE_TYPES),
        "node_note": "primary_nodes 为取证主图四节点；Material 是 REUSED_IN（同源复用）的扩展节点",
        "edges": {k: v for k, v in EDGE_TYPES.items()},
        "provenance_fields": list(provenance_fields()),
        "registered_props": all_registered_props(),
        "rules": ["图像字节不进图（只带 object_key / vector_ref）",
                  "边名一律 ASCII 大写蛇形（跨 OpenSPG/Neo4j 两端可移植）",
                  "溯源字段写入时登记，禁止直连 Cypher 事后补写（R4）"],
        "pg_edge_ddl": PG_EDGE_TABLE_DDL,
    })


@router.get("/subgraph", summary="元素邻域子图（前端可视化直接吃）")
async def subgraph(element_id: str = Query(...), depth: int = Query(default=1, ge=1, le=2)):
    g = graph_gateway()
    nodes: List[dict] = []
    edges: List[dict] = []
    self_node = g.get_node("Element", element_id)
    if self_node is None:
        return require(False, f"图里没有该元素节点：{element_id}（可能图谱回写未执行或已重启 mock）")
    nodes.append(self_node)
    for etype in EDGE_TYPES:
        # direction="any"：语义无向的边（SAME_ORIGIN）只查 out 会漏掉对侧进来的那条
        for nb in g.neighbors("Element", element_id, etype, "any"):
            if nb.get("id"):
                nodes.append(nb)
            edges.append({"src": nb.get("src", element_id), "dst": nb.get("dst", element_id),
                          "type": etype})
    st = g.status()
    return ok_response({"root": element_id, "depth": depth, "backend": st.get("backend"),
                        "persistent": st.get("persistent"),
                        "nodes": _dedup(nodes), "edges": edges,
                        # 空图与"图不可用"要分开说：否则前端把"后端是内存图"读成"这条素材没风险"
                        "note": st.get("note") or ""})


def _dedup(nodes: List[dict]) -> List[dict]:
    seen, out = set(), []
    for n in nodes:
        key = (n.get("label"), n.get("id"))
        if key in seen:
            continue
        seen.add(key)
        out.append(n)
    return out


@router.get("/reasoning", summary="四条推理的名字与 Cypher")
async def reasoning_list():
    return ok_response({
        "names": REASONING_NAMES,
        "cypher": {k: v for k, v in REASONING_QUERIES.items()},
        "fallback": "图库不可达或未启用时走 app.graph.reasoning 的 Python 实现（R9 离线兜底）",
        "neo4j": neo4j_gateway().status(),
    })


@router.post("/reasoning/{name}", summary="跑一条推理")
async def reasoning_run(name: str = Path(...), element_id: str = Body(default="", embed=True),
                        category: str = Body(default="", embed=True)):
    if name not in REASONING_NAMES:
        return require(False, f"未知推理 {name}；可选：{REASONING_NAMES}")
    try:
        rows = run_reasoning(name, element_id=element_id, category=category)
    except Exception as exc:      # noqa: BLE001
        return fail_response(f"推理执行失败：{exc}", stage="graph")
    return ok_response({"name": name, "element_id": element_id, "total": len(rows), "rows": rows})


@router.get("/stats", summary="图谱计数与后端水位")
async def stats():
    return ok_response({"graph": graph_gateway().status(), "neo4j": neo4j_gateway().status()})
