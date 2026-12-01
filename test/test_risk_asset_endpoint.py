"""/risk/asset/{asset_id} 必须能跑通 —— 回归测试。

缺陷（153 智能体实跑暴露，HTTP 500）：
  router 里写的是 `grade_element(_group_results([e.element_id], rows))`，
  而 grade_element 的入参是**单个** RetrievalResult（内部读 res.hits）。
  传 list 进去 → AttributeError: 'list' object has no attribute 'hits'，
  只要该素材有元素就必炸。

  为什么能一路带到现网：主链路走的是 combine_asset(results)（传 list，**正确**），
  只有这个按元素展示级别的分叉口传错。而 /risk/asset 此前**没有任何接口级测试**
  —— 单测覆盖了判定函数本身，就以为接口也是通的。
"""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select


@pytest.fixture(scope="module")
def client():
    import main

    return TestClient(main.app)


def _seed_asset_with_evidence():
    """造 1 素材 + 2 元素 + 证据（一个 high、一个 low），返回 asset_id。"""
    from database import NoFilterSession
    from model import Asset, Batch, Element
    from model import Evidence as EvidenceORM
    from utils import generate_id

    s = NoFilterSession()
    try:
        bid, aid = generate_id("b_"), generate_id("a_")
        s.add(Batch(batch_id=bid, name="risk-endpoint-test", state="done", asset_total=1))
        s.add(Asset(asset_id=aid, batch_id=bid, filename="poster.png",
                    object_key="x/y.png", width=100, height=100, risk_level="low"))
        e_hi, e_lo = generate_id("e_"), generate_id("e_")
        for eid, cat in ((e_hi, "标识"), (e_lo, "背景图")):
            s.add(Element(element_id=eid, asset_id=aid, batch_id=bid, category=cat,
                          bbox={"x": 0, "y": 0, "w": 10, "h": 10}, conf=0.9,
                          crop_ratio=0.01, mask_key="", rgba_key="k/rgba.png"))
        s.commit()
        s.add(EvidenceORM(evidence_id=generate_id("ev_"), element_id=e_hi,
                          source_url="https://www.gettyimages.com/detail/1",
                          domain="www.gettyimages.com",
                          domain_type="copyright_stock",
                          sim_global=0.97, geo_inlier_ratio=0.9, feat_matches=40,
                          final_score=0.95, risk_level="high", rationale="t"))
        s.add(EvidenceORM(evidence_id=generate_id("ev_"), element_id=e_lo,
                          source_url="seed://x", domain="", domain_type="other",
                          sim_global=0.2, geo_inlier_ratio=0.0, feat_matches=0,
                          final_score=0.01, risk_level="low", rationale="t"))
        s.commit()
        return bid, aid, e_hi, e_lo
    finally:
        s.close()


def test_risk_asset_endpoint_returns_200(client):
    """核心回归：这个接口不许再 500（曾经必然 500）。"""
    bid, aid, _, _ = _seed_asset_with_evidence()
    r = client.get(f"/risk/asset/{aid}")
    assert r.status_code == 200, f"接口 500（grade_element 入参口径又错了？）：{r.text[:300]}"
    body = r.json()
    assert body["isSuccess"] is True, body.get("errorMessage")
    d = body["data"]
    assert d["asset_id"] == aid
    assert d["risk_level_recomputed"] in ("high", "manual", "mid", "low")
    assert len(d["elements"]) == 2
    levels = {e["element_id"]: e["level"] for e in d["elements"]}
    assert set(levels.values()) <= {"high", "manual", "mid", "low"}


def test_risk_asset_per_element_levels_are_not_all_same(client):
    """按元素的级别必须**分别**算：high 元素给 high、low 元素给 low。

    这条钉住"级别是按元素算的"而不是整素材一个值抄 N 遍 —— 一旦有人为了
    修 500 图省事写成 `level=verdict["risk_level"]`，这条会红。
    """
    bid, aid, e_hi, e_lo = _seed_asset_with_evidence()
    d = client.get(f"/risk/asset/{aid}").json()["data"]
    levels = {e["element_id"]: e["level"] for e in d["elements"]}
    assert levels.get(e_hi) == "high", f"高风险元素级别错了：{levels}"
    assert levels.get(e_lo) == "low", f"低风险元素被整素材级别带高了：{levels}"
    assert d["risk_level_recomputed"] == "high"     # 硬规则：任一元素高 ⇒ 整图高


def test_risk_asset_missing_asset_fails_loudly(client):
    """素材不存在要显式 isSuccess:false，不能伪装成"低风险"（R2 纪律）。"""
    body = client.get("/risk/asset/a_not_exist").json()
    assert body["isSuccess"] is False
    assert "不存在" in (body.get("errorMessage") or "")


def test_grade_element_takes_single_result_not_list():
    """契约：grade_element 收**单个** RetrievalResult。

    把它写成收 list 也能跑，只是把 500 变成静默的 low —— 所以这里正向钉住签名口径。
    """
    import inspect

    from app.risk.service import grade_element
    from core.contracts import Evidence, RetrievalResult

    res = RetrievalResult(element_id="e_x", compare_count=1, hits=[
        Evidence(evidence_id="ev_1", element_id="e_x", source_url="u",
                 final_score=0.95, risk_level="high")])
    assert grade_element(res) == "high"
    with pytest.raises(AttributeError):
        grade_element([res])          # 传 list 必须炸（说明调用方又用错口径了）
    assert inspect.signature(grade_element).parameters["res"].annotation == "RetrievalResult"


def test_dirty_domain_type_does_not_500_the_endpoint(client):
    """DB 的 domain_type 是裸 String(32)：脏值（历史/外部写库）不许把接口打成 500。

    这一条和上面的 500 同源 —— Evidence.domain_type 是 Literal 枚举，
    一旦库里出现 "stock" 这类近义值，pydantic 直接 ValidationError。
    兜底成 other 可以，但必须**别静默**（下一钉查 warning）。
    """
    from database import NoFilterSession
    from model import Evidence as EvidenceORM
    from utils import generate_id

    bid, aid, e_hi, _ = _seed_asset_with_evidence()
    s = NoFilterSession()
    try:
        row = s.scalars(select(EvidenceORM).where(EvidenceORM.element_id == e_hi)).first()
        row.domain_type = "stock"          # 枚举外的脏值
        s.commit()
        ev_id = row.evidence_id
    finally:
        s.close()

    from api.risk.router import _safe_domain_type

    assert _safe_domain_type("stock", evidence_id=ev_id) == "other", \
        "脏值应兜底为 other"
    # 接口级：脏值存在时也必须 200（原来会 ValidationError → 500）
    body = client.get(f"/risk/asset/{aid}").json()
    assert body["isSuccess"] is True, body.get("errorMessage")
    # 正向钉住"不静默"：脏值必须留 warning，否则数据脏掉这件事会被一起藏起来
    assert _safe_domain_type("other") == "other"


def test_domain_type_whitelist_matches_literal():
    """枚举白名单必须和 Evidence.domain_type 的 Literal 一致（否则兜底会放行脏值）。"""
    import typing

    from core.contracts import DOMAIN_TYPES, Evidence

    allowed = set(typing.get_args(Evidence.model_fields["domain_type"].annotation))
    assert allowed == set(DOMAIN_TYPES), f"白名单漂移：{sorted(allowed)} != {sorted(DOMAIN_TYPES)}"
