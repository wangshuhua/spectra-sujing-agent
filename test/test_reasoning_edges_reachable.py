"""图谱四条推理：边必须真的落得下来，否则「可演示推理」只是文档口径。

踩过的坑（都在 153 真实数据上复现过）：
  · mock 向量后端的标量 meta 要 `save_mock()` 落盘、**新进程**才读得回来，
    于是链路内跑的 `_link_same_origin()` 看到的候选 meta 恒为 {} →
    SAME_ORIGIN 一条都不建，且不报错、不告警（静默空转）。
  · `upsert_edge` 只写边不写目标节点 → 即便有边，`get_node` 取不到属性，
    推理 Python 实现里的 `if node and node.get("batch_id")` 也把它过滤光。
判据都写成"回填函数在给定账本下必须产出非空边"，不依赖 153 的现网数据。
"""
from __future__ import annotations

import json

import numpy as np
import pytest

from config import COLL_DINO, RISK_HIGH_TH


@pytest.fixture()
def ledger(tmp_path, monkeypatch):
    """一个最小可信账本：两张图、同一份像素、分属两个批次。"""
    from core.storage import openspg_client

    monkeypatch.setenv("GRAPH_BACKEND", "mock")
    monkeypatch.setattr(openspg_client, "GRAPH_BACKEND", "mock")
    return openspg_client.GraphGateway()


def _seed_vector_gateway(tmp_path, monkeypatch):
    """给向量账塞两条同向量的历史记录（不同批次），meta 齐全。"""
    from core.storage import milvus_client

    vec = np.zeros(1024, dtype="float32")
    vec[0] = 1.0
    g = milvus_client.VectorGateway(mock_root=tmp_path / "mv")
    g.upsert(COLL_DINO, "e_a", vec, {"batch_id": "b_1", "category": "标识",
                                     "brand": "NIKE", "element_rgba_key": "b_1/e_a/rgba.png"})
    g.upsert(COLL_DINO, "e_b", vec, {"batch_id": "b_2", "category": "标识",
                                     "brand": "NIKE", "element_rgba_key": "b_2/e_b/rgba.png"})
    return g, vec


def test_recon_script_links_cross_batch(tmp_path, monkeypatch):
    import importlib.util
    from pathlib import Path

    from core.storage import milvus_client, openspg_client

    g, _vec = _seed_vector_gateway(tmp_path, monkeypatch)
    monkeypatch.setattr(milvus_client, "vector_gateway", lambda: g)

    spec = importlib.util.spec_from_file_location(
        "recon", str(Path(__file__).resolve().parents[1] / "scripts" / "91_recon_graph_edges.py"))
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    graph = openspg_client.GraphGateway()
    assert graph.backend == "mock"
    # ★ 推理侧读的是 graph_gateway() 全局单例。测试若自己 new 一个 GraphGateway，
    #   回填写进的是测试那本账、推理读的是另一本空账 → 断言必然假失败。
    #   这里显式把单例换成同一实例，"写进去的账"与"推理读的账"才是同一本。
    monkeypatch.setattr(openspg_client, "_gateway", graph)
    scanned, created, samples = mod.rebuild_same_origin(graph, dry_run=False,
                                                        limit=10, max_per_element=5)
    assert scanned >= 2, "两个批次的元素都应被扫到"
    assert created >= 1, "跨批次且 COSINE ≥ RISK_HIGH_TH 必须连同源边（此前恒为 0 就是空转）"
    assert samples and samples[0]["same_origin_batch_id"] != samples[0]["batch_id"]
    assert samples[0]["sim"] >= RISK_HIGH_TH

    # 推理侧真的读得到（不是只有边表里有记录）
    from app.graph import reasoning

    rows = reasoning.run("跨批次同源", element_id=samples[0]["element_id"])
    assert rows, "「跨批次同源」推理必须能查出至少一条，否则该演示屏不存在"
    assert rows[0]["batch_id"] == samples[0]["same_origin_batch_id"]
    print(json.dumps(rows[0], ensure_ascii=False))


def test_same_origin_skips_same_batch(tmp_path, monkeypatch):
    """同批次内部重复（同一次上传切出多个相似元素）不算跨批次复用。"""
    import importlib.util
    from pathlib import Path

    from core.storage import milvus_client, openspg_client

    vec = np.zeros(1024, dtype="float32")
    vec[1] = 1.0
    g = milvus_client.VectorGateway(mock_root=tmp_path / "mv2")
    for eid in ("e_x", "e_y"):
        g.upsert(COLL_DINO, eid, vec, {"batch_id": "b_same", "category": "标识",
                                       "element_rgba_key": f"b_same/{eid}/rgba.png"})
    monkeypatch.setattr(milvus_client, "vector_gateway", lambda: g)

    spec = importlib.util.spec_from_file_location(
        "recon2", str(Path(__file__).resolve().parents[1] / "scripts" / "91_recon_graph_edges.py"))
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    _s, created, _samples = mod.rebuild_same_origin(openspg_client.GraphGateway(),
                                                    dry_run=False, limit=10, max_per_element=5)
    assert created == 0, "同批次不得连同源边"


def test_license_gap_never_fabricates_scope(tmp_path, monkeypatch):
    """许可缺口只登记"真实 URL 但口径未知"的来源；seed:// 占位不得计入。"""
    import importlib.util
    from pathlib import Path

    from core.storage import openspg_client

    graph = openspg_client.GraphGateway()
    graph.upsert_node("Element", "e_1", {"element_id": "e_1", "category": "标识",
                                         "batch_id": "b_1", "risk_level": "high"})
    graph.upsert_node("Source", "s_real", {"source_key": "s_real",
                                           "source_url": "https://some-stock.example/123",
                                           "domain": "some-stock.example", "domain_type": "other"})
    graph.upsert_node("Source", "s_seed", {"source_key": "s_seed",
                                           "source_url": "seed://e_9", "domain": "",
                                           "domain_type": "other"})
    graph.upsert_node("License", "unknown", {"license_key": "unknown", "license_type": "unknown",
                                             "scope": "unknown"})
    graph.upsert_edge("FROM_SOURCE", "e_1", "s_real")
    graph.upsert_edge("FROM_SOURCE", "e_1", "s_seed")
    graph.upsert_edge("RESTRICTED_BY", "s_real", "unknown")
    graph.upsert_edge("RESTRICTED_BY", "s_seed", "unknown")

    spec = importlib.util.spec_from_file_location(
        "recon3", str(Path(__file__).resolve().parents[1] / "scripts" / "91_recon_graph_edges.py"))
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    created, samples = mod.rebuild_license_gap(graph, dry_run=False)
    assert created == 1, f"只登记可核对 URL 的来源，实际 {created}（seed:// 必须排除）"
    assert samples[0]["source_key"] == "s_real"


def test_dangling_same_origin_edge_is_not_silent_empty(tmp_path, monkeypatch):
    """回填只 upsert_edge、不 upsert 目标节点时，推理必须**报错**而不是返回空。

    这是本轮在 153 现网真实踩到的形态：SAME_ORIGIN 边表里有记录，
    但 POST /graph/reasoning/跨批次同源 恒返回 total=0 —— 界面于是显示
    "该元素无跨批次复用"，把工程缺陷包装成了业务结论（最坏的一种通过）。
    """
    from core.storage import openspg_client

    graph = openspg_client.GraphGateway()
    monkeypatch.setattr(openspg_client, "_gateway", graph)
    graph.upsert_node("Element", "e_src", {"element_id": "e_src", "batch_id": "b_1"})
    graph.upsert_edge("SAME_ORIGIN", "e_src", "e_ghost", {"sim": 0.99})   # 目标节点缺失

    from app.graph import reasoning

    with pytest.raises(reasoning.GraphDataError, match="不存在"):
        reasoning.run("跨批次同源", element_id="e_src")

    # 边在、节点在，但判据字段 batch_id 缺失 —— 同样不得静默
    graph.upsert_node("Element", "e_ghost", {"element_id": "e_ghost", "category": "标识"})
    with pytest.raises(reasoning.GraphDataError, match="batch_id"):
        reasoning.run("跨批次同源", element_id="e_src")


def test_recon_script_writes_target_nodes_not_only_edges(tmp_path, monkeypatch):
    """回填脚本自身必须成对写"边 + 目标节点"，否则上一条判据就会在现网触发。"""
    import importlib.util
    from pathlib import Path

    from core.storage import milvus_client, openspg_client

    g, _vec = _seed_vector_gateway(tmp_path, monkeypatch)
    monkeypatch.setattr(milvus_client, "vector_gateway", lambda: g)

    spec = importlib.util.spec_from_file_location(
        "recon_nodes", str(Path(__file__).resolve().parents[1] / "scripts" / "91_recon_graph_edges.py"))
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    graph = openspg_client.GraphGateway()
    _s, _c, samples = mod.rebuild_same_origin(graph, dry_run=False, limit=10, max_per_element=5)
    assert samples
    target = samples[0]["same_origin_element_id"]
    node = graph.get_node("Element", target)
    assert node is not None, f"同源目标 {target} 只有边没有节点（悬空边）"
    assert node.get("batch_id") == samples[0]["same_origin_batch_id"], \
        "目标节点 batch_id 必须是被指向那一批次 —— 推理判据 a.batch_id <> b.batch_id 靠它"
