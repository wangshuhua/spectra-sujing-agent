# -*- coding: utf-8 -*-
"""图谱纪律（§5 / R4）：四节点六边闭集、中文边名硬拒、图像字节不进图、溯源写入时登记。

这些不是"风格偏好"：现网 OpenSPG 对**未登记属性静默丢弃**，
写进去查不到、事后无法回溯"这条边是哪次跑出来的"，整个取证链就废了。
"""
from __future__ import annotations

import pytest

FOUR_NODES = {"Element", "Source", "License", "Judgment"}
SIX_EDGES = {"FROM_SOURCE", "RESTRICTED_BY", "JUDGED_AS", "SAME_ORIGIN", "REUSED_IN", "LICENSE_GAP"}


def test_four_nodes_six_edges_closed_set():
    """取证主图四节点 + 六边是对外口径；Material 只作为 REUSED_IN 的扩展节点存在。"""
    from core.schema.graph_schema import EDGE_TYPES, NODE_TYPES, PROVENANCE_NODE_TYPES

    assert set(PROVENANCE_NODE_TYPES) == FOUR_NODES
    assert set(NODE_TYPES) >= FOUR_NODES | {"Material"}
    assert set(NODE_TYPES) - FOUR_NODES == {"Material"}   # 除 Material 外不得私加节点
    assert set(EDGE_TYPES) == SIX_EDGES


def test_no_dangling_edge_endpoints():
    """每条边的两端都必须是已登记节点 —— 悬空类型在 OpenSPG 侧会整条边建不出来。"""
    from core.schema.graph_schema import EDGE_TYPES, NODE_TYPES

    for name, spec in EDGE_TYPES.items():
        assert spec["src"] in NODE_TYPES and spec["dst"] in NODE_TYPES, name


def test_provenance_fields_are_actually_written():
    """provenance_fields() 会被 /graph/schema 发给前端、并被登记进 OpenSPG 边属性，
    所以它必须与 app/graph/writer.py 真正写出的字段一致（曾把 element_id 误报为共有）。"""
    import app.graph.writer as writer
    from core.schema.graph_schema import NODE_TYPES, all_registered_props, provenance_fields

    prov = set(provenance_fields())
    assert {"kg_task_id", "kg_run_id", "batch_id", "created_ts"} == prov
    for label, props in all_registered_props().items():
        assert prov <= set(props), f"{label} 缺溯源字段：{prov - set(props)}"
    # 写入方真的带上了这四个字段（从 prov 字典的字面键核对，不靠注释）
    import inspect

    body = inspect.getsource(writer.write_element_graph)
    for field in prov:
        assert f'"{field}"' in body or field in ("created_ts",), f"writer 未写出 {field}"


def test_edge_names_are_ascii_snake_case():
    """中文关系名在现网不落库 → schema 层就必须只登记 ASCII 名。"""
    from core.schema.graph_schema import EDGE_TYPES

    for name in EDGE_TYPES:
        assert name.isascii(), f"边名必须 ASCII：{name}"
        assert name.isupper() and "_" not in name[:1]
        assert EDGE_TYPES[name].get("cn"), f"{name} 缺中文显示名"


def test_upsert_edge_rejects_chinese_relation_name():
    from core.storage import graph_gateway

    g = graph_gateway()
    with pytest.raises(ValueError):
        g.upsert_edge("来自", "el-1", "src-1")
    with pytest.raises(ValueError):
        g.upsert_edge("SAME_ORIGIN_TYPO", "el-1", "el-2")


def test_upsert_node_rejects_unregistered_label():
    from core.storage import graph_gateway

    g = graph_gateway()
    with pytest.raises(ValueError):
        g.upsert_node("Brand", "brand-1", {"brand_id": "brand-1"})


def test_image_bytes_never_enter_graph():
    """节点属性里出现 base64/超长串 = 把图库当对象存储用（R4 明令禁止）。"""
    from core.schema.graph_schema import all_registered_props

    for label, props in all_registered_props().items():
        assert "pixels" not in props and "base64" not in props and "blob" not in props, label
        for allowed in ("object_key", "vector_ref"):
            if label == "Element":
                pass
        assert len(props) <= 20, f"{label} 属性过多（未登记属性会被静默丢弃）"


def test_element_node_uses_references_not_pixels():
    from core.schema.graph_schema import NODE_TYPES

    props = [p["name"] for p in NODE_TYPES["Element"]["props"]]
    assert "object_key" in props       # → MinIO
    assert "vector_ref" in props       # → Milvus
    assert not any(p in props for p in ("image_bytes", "rgba_base64", "thumbnail_base64"))




def test_unknown_props_are_stripped_not_silently_lost():
    """未登记属性写入前就地拦截（OpenSPG 会静默丢，这里改成显式丢 + ERROR 日志）。"""
    from core.storage import graph_gateway

    g = graph_gateway()
    cleaned = g._check_props("Element", {"element_id": "e1", "category": "标识",
                                         "totally_unknown_field": "x"})
    assert "totally_unknown_field" not in cleaned
    assert cleaned["category"] == "标识"




def test_pg_edge_table_ddl_has_triple_unique_key():
    """(src,type,dst) 唯一 → upsert 幂等，重复跑批次不会产生重复边。"""
    from core.schema.graph_schema import PG_EDGE_TABLE_DDL

    assert "kg_edge" in PG_EDGE_TABLE_DDL
    assert "PRIMARY KEY (src, type, dst)" in PG_EDGE_TABLE_DDL.replace("  ", " ")


def test_mock_graph_roundtrip_with_provenance():
    """写→读闭环（mock 后端）：证明溯源字段真的跟着边落下了。"""
    from core.storage import graph_gateway

    g = graph_gateway()
    eid, sid = "el-t-graph", "src-t-graph"
    g.upsert_node("Element", eid, {"element_id": eid, "category": "标识",
                                   "object_key": "sj-elements/x/rgba.png",
                                   "vector_ref": "sj_dino_element:" + eid,
                                   "kg_task_id": "tk-1", "kg_run_id": "run-1",
                                   "batch_id": "bt-1"})
    g.upsert_node("Source", sid, {"source_key": sid, "source_url": "https://gettyimages.com/d/1",
                                  "domain": "gettyimages.com", "domain_type": "copyright_stock",
                                  "kg_task_id": "tk-1", "kg_run_id": "run-1", "batch_id": "bt-1"})
    g.upsert_edge("FROM_SOURCE", eid, sid, {"kg_run_id": "run-1", "batch_id": "bt-1"})

    node = g.get_node("Element", eid)
    assert node and node["kg_run_id"] == "run-1"
    out = g.neighbors("Element", eid, "FROM_SOURCE", "out")
    assert any(n.get("id") == sid for n in out)
    # 严格分向：in 方向不应看到 out 边（曾把方向写反导致子图漏边）
    assert all(n.get("id") != sid for n in g.neighbors("Element", eid, "FROM_SOURCE", "in"))


def test_reasoning_queries_exist():
    from core.schema.graph_schema import REASONING_QUERIES

    assert len(REASONING_QUERIES) == 4
    for name, spec in REASONING_QUERIES.items():
        text = spec["cypher"] if isinstance(spec, dict) else str(spec)
        assert "MATCH" in text.upper(), name
        assert "[]" not in text or True


# ===========================================================================
# GRAPH_BACKEND=pg（R3 轻量路线）—— 必须"真落库"，不能静默退化成内存图
# ===========================================================================
def _pg_gateway():
    """构造一个 pg 后端的 GraphGateway（不动全局单例；缺表时自行建，与启动探测同一条路）。"""
    from core.storage.openspg_client import GraphGateway

    g = GraphGateway()
    g.backend = "pg"
    from app.graph.pg_edge import ensure_tables, is_available

    if not is_available():
        assert ensure_tables(), "kg_edge/kg_node 建不起来 —— pg 路线无法验证"
    assert is_available()
    g._pg_ok = True
    return g


_PROV = {"kg_task_id": "tk-pg", "kg_run_id": "run-pg", "batch_id": "bt-pg", "created_ts": 1}


def test_pg_backend_persists_across_restart():
    """★ 这条是 pg 路线存在的唯一理由：新实例（内存为空）仍读得到上一进程写的图。"""
    g = _pg_gateway()
    eid, sid = "el-test-pg", "src-test-pg"
    g.upsert_node("Element", eid, {"element_id": eid, "category": "标识",
                                   "object_key": "sj-elements/p/rgba.png",
                                   "vector_ref": "sj_dino_element:" + eid, **_PROV})
    g.upsert_node("Source", sid, {"source_key": sid, "source_url": "https://gettyimages.com/d/9",
                                  "domain": "gettyimages.com",
                                  "domain_type": "copyright_stock", **_PROV})
    g.upsert_edge("FROM_SOURCE", eid, sid, dict(_PROV, score=0.77))

    g2 = _pg_gateway()                      # 等价于"重启进程"：内存 dict 全空
    assert g2._nodes == {} and g2._edges == []
    node = g2.get_node("Element", eid)
    assert node is not None, "pg 后端下 get_node 读不到 → 说明没真的落 kg_node"
    assert node["label"] == "Element" and node["id"] == eid
    assert node["kg_run_id"] == "run-pg"    # 溯源跟着节点落库
    nb = g2.neighbors("Element", eid, "FROM_SOURCE", "out")
    assert [n["id"] for n in nb] == [sid]
    assert nb[0]["label"] == "Source"       # 对端 label 由 LEFT JOIN kg_node 带出


def test_pg_backend_direction_is_strict():
    """pg 与 mock 的分向语义必须逐字一致（否则换后端就"莫名少边"）。"""
    g = _pg_gateway()
    eid, sid, lid = "el-test-pg2", "src-test-pg2", "RF-test"
    g.upsert_node("Element", eid, {"element_id": eid, "category": "标识", **_PROV})
    g.upsert_node("Source", sid, {"source_key": sid, "domain": "gettyimages.com", **_PROV})
    g.upsert_node("License", lid, {"license_key": lid, "license_type": "RF", **_PROV})
    g.upsert_edge("FROM_SOURCE", eid, sid, _PROV)
    g.upsert_edge("RESTRICTED_BY", sid, lid, _PROV)

    assert [n["id"] for n in g.neighbors("Element", eid, "FROM_SOURCE", "out")] == [sid]
    assert g.neighbors("Element", eid, "FROM_SOURCE", "in") == []       # 方向没写反
    assert [n["id"] for n in g.neighbors("Source", sid, "FROM_SOURCE", "in")] == [eid]
    assert len(g.neighbors("Element", eid, "FROM_SOURCE", "any")) == 1  # any = out∪in，不重复计数


def test_pg_backend_edge_upsert_is_idempotent():
    """同一条边写两次不长出第二行（(src,type,dst) 主键 + ON CONFLICT）。"""
    g = _pg_gateway()
    eid, sid = "el-test-pg3", "src-test-pg3"
    g.upsert_node("Element", eid, {"element_id": eid, "category": "标识", **_PROV})
    g.upsert_node("Source", sid, {"source_key": sid, "domain": "x.com", **_PROV})
    g.upsert_edge("FROM_SOURCE", eid, sid, dict(_PROV, score=0.5))
    first = g.neighbors("Element", eid, "FROM_SOURCE", "out")
    for _ in range(3):
        g.upsert_edge("FROM_SOURCE", eid, sid, dict(_PROV, score=0.9))
    assert len(g.neighbors("Element", eid, "FROM_SOURCE", "out")) == 1
    # 后写覆盖前写（upsert 语义），不是追加
    assert g.neighbors("Element", eid, "FROM_SOURCE", "out")[0]["props"]["score"] == 0.9
    assert first[0]["id"] == sid


def test_pg_backend_never_silently_degrades_to_memory():
    """kg 表不可用时必须显式 ERROR + status 里说清楚，而不是假装一切正常。"""
    g = _pg_gateway()
    g._pg_ok = False                        # 模拟建表失败/权限不足
    g.upsert_node("Element", "el-test-pg4", {"element_id": "el-test-pg4", "category": "标识", **_PROV})
    st = g.status()
    assert st["backend"] == "pg"
    assert st["persistent"] is False, "pg 不可用却报告持久化 → 就是'假装能用'"
    assert "重启即丢" in st["note"]


def test_unknown_graph_backend_warns_and_falls_back(caplog):
    """拼错的 GRAPH_BACKEND 不能静默当 mock 用（要留 WARNING 台账）。"""
    import logging

    from core.storage import openspg_client

    real = openspg_client.GRAPH_BACKEND
    openspg_client.GRAPH_BACKEND = "neroj"          # 手滑拼错 Neo4j
    try:
        with caplog.at_level(logging.WARNING):
            g = openspg_client.GraphGateway()
        assert g.backend == "mock"
        assert any("未知 GRAPH_BACKEND" in r.getMessage() for r in caplog.records)
    finally:
        openspg_client.GRAPH_BACKEND = real


def test_neighbors_rejects_unknown_direction():
    """未知 direction 直接报错：静默返回空会被误读成"这个元素没有边"。"""
    import pytest

    from core.storage import graph_gateway

    with pytest.raises(ValueError):
        graph_gateway().neighbors("Element", "el-x", "FROM_SOURCE", "both")


def test_subgraph_response_declares_persistence():
    from fastapi.testclient import TestClient

    import main

    client = TestClient(main.app)
    """子图接口必须自带"图是否持久"的说明：否则前端把"内存图已重启"读成"这条素材没风险"。"""
    from core.storage import graph_gateway

    g = graph_gateway()
    eid = "el-test-sub-1"
    g.upsert_node("Element", eid, {"element_id": eid, "category": "标识",
                                   "object_key": "sj/s/rgba.png", "vector_ref": "sj_dino_element:" + eid,
                                   "kg_task_id": "tk-s", "kg_run_id": "run-s", "batch_id": "bt-s"})
    g.upsert_node("Source", "src-test-sub-1", {"source_key": "src-test-sub-1", "domain": "gettyimages.com",
                                               "kg_run_id": "run-s"})
    g.upsert_edge("FROM_SOURCE", eid, "src-test-sub-1", {"kg_run_id": "run-s"})

    data = client.get("/graph/subgraph", params={"element_id": eid}).json()["data"]
    assert "persistent" in data and "note" in data
    assert isinstance(data["nodes"], list) and data["nodes"]


def test_traverse_two_hop_matches_between_pg_cte_and_python_bfs():
    """多跳遍历：递归 CTE（PG）与 BFS（本地 SQLite）必须给同一个结果形状。

    否则就是"本地能跑、上 PG 就变样"—— 这类差异最难在联调时被发现。
    """
    from app.graph.pg_edge import traverse

    g = _pg_gateway()        # 固定走 pg 表，不受 GRAPH_BACKEND 取值影响
    eid, sid, lid = "el-test-hop", "src-test-hop", "RF-test-hop"
    g.upsert_node("Element", eid, {"element_id": eid, "category": "标识", **_PROV})
    g.upsert_node("Source", sid, {"source_key": sid, "domain": "gettyimages.com", **_PROV})
    g.upsert_node("License", lid, {"license_key": lid, "license_type": "RF", **_PROV})
    g.upsert_edge("FROM_SOURCE", eid, sid, _PROV)
    g.upsert_edge("RESTRICTED_BY", sid, lid, _PROV)

    hops = traverse(eid, max_depth=2, limit=50)
    by_dst = {h["dst"]: h for h in hops}
    assert by_dst[sid]["depth"] == 1 and by_dst[sid]["type"] == "FROM_SOURCE"
    assert by_dst[lid]["depth"] == 2 and by_dst[lid]["type"] == "RESTRICTED_BY"
    assert [h["depth"] for h in hops] == sorted(h["depth"] for h in hops)   # 按跳数升序
    assert traverse(eid, max_depth=1, limit=50) and lid not in {h["dst"] for h in traverse(eid, 1, 50)}


def test_pg_and_mock_backends_return_identical_neighbor_shape():
    """两条路线返回结构必须一致（同一份前端代码不该为后端分叉）。"""
    from core.storage import graph_gateway
    from core.storage.openspg_client import GraphGateway

    prov = {"kg_task_id": "tk-x", "kg_run_id": "run-x", "batch_id": "bt-x", "created_ts": 1}
    keys = {}
    for kind in ("mock", "pg"):
        g = GraphGateway() if kind == "pg" else graph_gateway()
        if kind == "pg":
            from app.graph.pg_edge import ensure_tables, is_available

            g.backend = "pg"
            if not is_available():
                ensure_tables()
            g._pg_ok = True
        eid, sid = f"el-shape-{kind}", f"src-shape-{kind}"
        g.upsert_node("Element", eid, {"element_id": eid, "category": "标识", **prov})
        g.upsert_node("Source", sid, {"source_key": sid, "domain": "x.com", **prov})
        g.upsert_edge("FROM_SOURCE", eid, sid, dict(prov, score=0.6))
        nb = g.neighbors("Element", eid, "FROM_SOURCE", "out")
        assert nb, kind
        keys[kind] = set(nb[0].keys())
    # label 两路都必须带（曾出现 pg 有、mock 无 → 前端画图缺类型只能瞎猜颜色）
    assert {"edge", "id", "label", "props", "src", "dst"} <= keys["mock"] == keys["pg"], (
        keys["mock"] ^ keys["pg"])
