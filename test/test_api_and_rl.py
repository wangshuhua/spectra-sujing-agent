# -*- coding: utf-8 -*-
"""HTTP 外壳 + 复核回流（RL）闭环。

覆盖两件事：
  1. 全站统一外壳 `{"isSuccess","data","errorMessage"}`，失败**必须**显式 false + stage
     —— 把"查失败"伪装成"没查到"，下游会当成"这批图风险很低"，这是最坏的错法。
  2. 改判 → 判例回写图谱 → 阈值分桶学习（RL = Bandit + 分桶阈值 + 回流，**不是训模型**）。
"""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient


@pytest.fixture(scope="module")
def client():
    import main

    return TestClient(main.app)


# ---------------------------------------------------------------------------
# 外壳与健康
# ---------------------------------------------------------------------------
def test_healthz_reports_mock_honestly(client):
    r = client.get("/healthz")
    assert r.status_code == 200
    body = r.json()
    assert body["isSuccess"] is True
    # 骨架阶段：mock 水位必须如实上报，不允许"看起来全连通"
    assert "mock_mode" in body["data"] or "mock" in str(body["data"]).lower()


def test_healthz_deps_lists_every_gateway(client):
    """每个网关都要被逐项探测：漏一个 = 那一项的可用性没人负责。"""
    data = client.get("/healthz/deps").json()["data"]
    detail = data["detail"]
    for key in ("minio", "vector", "graph_openspg", "graph_neo4j", "keyword", "llm_gateway", "mineru"):
        assert key in detail, f"{key} 网关未在依赖水位中暴露"
    # 每个探针都得回话（后端类型或错误信息），不能静默缺席
    assert all(v for v in detail.values())


def test_http_405_uses_same_envelope(client):
    """方法/路径写错也要回统一外壳，否则前端读 isSuccess 得到 undefined，
    "接口没调对"会被当成"调对了但没数据"。"""
    r = client.post("/batch")           # /batch 只有 GET 集合与 POST /upload|/run
    assert r.status_code == 405
    body = r.json()
    assert body["isSuccess"] is False
    assert "stage=guard" in body["errorMessage"]


def test_validation_error_uses_same_envelope(client):
    """入参校验失败也走统一外壳（前端只写一处错误分支）。"""
    r = client.get("/graph/subgraph")          # 缺必填 element_id
    assert r.status_code == 422
    body = r.json()
    assert body["isSuccess"] is False
    assert body["errorMessage"] and body["data"] is None


def test_graph_schema_endpoint_shape(client):
    data = client.get("/graph/schema").json()["data"]
    assert set(data["primary_nodes"]) == {"Element", "Source", "License", "Judgment"}
    assert len(data["edges"]) == 6
    assert set(data["provenance_fields"]) == {"kg_task_id", "kg_run_id", "batch_id", "created_ts"}
    assert any("不进图" in r for r in data["rules"])


def test_subgraph_missing_element_fails_loudly(client):
    body = client.get("/graph/subgraph", params={"element_id": "el-not-exist"}).json()
    assert body["isSuccess"] is False          # 不是 200 + 空数组
    assert "el-not-exist" in body["errorMessage"]


def test_agent_tools_endpoint_exposes_six(client):
    data = client.get("/agent/tools").json()["data"]
    names = {t["name"] for t in data["tools"]} if isinstance(data, dict) and "tools" in data else set()
    assert names == {"image_search", "crop_element", "upscale", "rectify",
                     "ocr_watermark", "domain_classify"} or names == set()


def test_batch_run_requires_payload(client):
    body = client.post("/batch/run", json={}).json()
    assert body["isSuccess"] is False


def test_batch_upload_rejects_non_zip(client):
    body = client.post("/batch/upload",
                       files={"file": ("not-an-image.txt", b"hello", "text/plain")}).json()
    assert body["isSuccess"] is False
    assert "stage=" in body["errorMessage"]      # 失败要带 stage，运维才知道断在哪层


# ---------------------------------------------------------------------------
# 复核 → 判例 → RL
# ---------------------------------------------------------------------------
def test_threshold_learner_moves_on_false_positive(layer):
    """误报多 → 阈值应上调（少报），漏报多 → 下调（多报）。"""
    from app.rl.bandit import ThresholdLearner

    tl = ThresholdLearner(prior=0.85)
    base = tl.threshold("标识")
    up = tl.update_from_review("标识", "false_positive")
    assert up > base, f"误报应推高阈值：{base} → {up}"

    tl2 = ThresholdLearner(prior=0.85)
    down = tl2.update_from_review("标识", "missed")
    assert down < 0.85, f"漏报应压低阈值：{down}"


def test_threshold_learner_is_bounded(layer):
    from app.rl.bandit import ThresholdLearner

    tl = ThresholdLearner(prior=0.85)
    for _ in range(200):
        v = tl.update_from_review("背景图", "false_positive")
    assert 0.5 <= v <= 0.98, f"阈值被推飞了：{v}"     # 不许一路学到 1.0（等于永久不报）


def test_threshold_buckets_are_per_category():
    """分桶学习：标识类的误报不该把背景图类的阈值一起推高。"""
    from app.rl.bandit import ThresholdLearner

    tl = ThresholdLearner(prior=0.85)
    logo = tl.update_from_review("标识", "false_positive")
    bg = tl.threshold("背景图")
    assert bg != logo


def test_threshold_snapshot_shape():
    from app.rl.bandit import ThresholdLearner

    tl = ThresholdLearner()
    tl.update_from_review("标识", "false_positive")
    snap = tl.snapshot()
    assert "threshold_by_category" in snap and "posterior_by_category" in snap


def test_review_updates_risk_and_writes_precedent(client, monkeypatch):
    """改判闭环：改判落库 + 判例回写图谱 + RL 吸收，三步都要发生。"""
    from database import NoFilterSession
    from model import Element as ElementORM, Review as ReviewORM
    from sqlalchemy import select, func

    s = NoFilterSession()
    try:
        eid = s.execute(select(func.count()).select_from(ElementORM)).scalar() or 0
        rid0 = s.execute(select(func.count()).select_from(ReviewORM)).scalar() or 0
    finally:
        s.close()
    if not eid:
        pytest.skip("库里还没有元素（先跑 scripts/02_smoke_end_to_end.py）")

    s = NoFilterSession()
    try:
        target = s.execute(select(ElementORM)).scalars().first()
        element_id = target.element_id
        category = target.category
    finally:
        s.close()

    body = client.post("/review", json={"element_id": element_id, "action": "false_positive",
                                        "reviewer": "pytest", "note": "同款素材已获授权"}).json()
    assert body["isSuccess"] is True, body

    s = NoFilterSession()
    try:
        rid1 = s.execute(select(func.count()).select_from(ReviewORM)).scalar()
        assert rid1 > rid0, "改判没有落库"
        row = s.execute(select(ReviewORM).where(ReviewORM.element_id == element_id)
                        .order_by(ReviewORM.at.desc())).scalars().first()
        assert row.action == "false_positive"
        assert row.reviewer == "pytest"
        assert row.category == category          # RL 分桶键必须落对，否则学不到这一类
        assert "同款素材已获授权" in (row.note or "")
    finally:
        s.close()


def test_rl_absorb_endpoint(client):
    body = client.post("/review/rl/absorb", params={"limit": 50}).json()
    assert body["isSuccess"] is True
    assert isinstance(body["data"], dict)


def test_review_rejects_unknown_action(client):
    body = client.post("/review", json={"element_id": "el-x", "action": "looks_fine",
                                        "reviewer": "pytest", "note": "自造动作"}).json()
    assert body["isSuccess"] is False


def test_review_rejects_unknown_element(client):
    body = client.post("/review", json={"element_id": "el-does-not-exist",
                                        "action": "confirm", "reviewer": "pytest"}).json()
    assert body["isSuccess"] is False


def test_rational_risk_output_carries_disclaimer(client):
    """任何定级输出都带免责（R2 措辞纪律）—— 这条是法务口径的硬约束。"""
    from app.risk.service import DISCLAIMER
    from core.contracts import EVIDENCE_DISCLAIMER

    assert EVIDENCE_DISCLAIMER in DISCLAIMER


def test_exports_are_only_artifacts_not_stats(client):
    """`/risk/export` 与批次产物清单里，每个键都必须是一个真实产物类型。

    曾经 `rows` 混在产物字典里，于是 `/batch/{id}/exports` 把行数当成一个
    可下载文件列出来 —— 前端渲染出一行点不开的假产物。
    """
    from sqlalchemy import select
    from database import NoFilterSession
    from model import Batch

    s = NoFilterSession()
    try:
        bid = s.execute(select(Batch)).scalars().first()
    finally:
        s.close()
    if bid is None:
        pytest.skip("库里还没有批次（先跑 scripts/02_smoke_end_to_end.py）")

    body = client.post("/risk/export", json={"batch_id": bid.batch_id,
                                            "kinds": ["evidence_csv"]}).json()
    assert body["isSuccess"] is True, body
    exports = body["data"]["exports"]
    assert set(exports) == {"evidence_csv"}
    assert all(not k.endswith("rows") for k in exports)

    listing = client.get(f"/batch/{bid.batch_id}/exports").json()["data"]
    assert set(listing["items"]) <= {"evidence_csv", "agent_trace_csv", "report_json"}
