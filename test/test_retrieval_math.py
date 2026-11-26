# -*- coding: utf-8 -*-
"""混合检索算式（§6）：RRF k=60 → 归一 → 几何校验 → 组合打分 → 灰色带 → 定级。

这些是**纯算式**测试，不碰任何存储：算式一旦被人"顺手优化"掉，
赛题的取证口径就变了，所以逐条锁死。
"""
from __future__ import annotations

from core.contracts import GeoCheck


# ---------------------------------------------------------------------------
# RRF
# ---------------------------------------------------------------------------
def test_rrf_k_is_60():
    from config import RRF_K

    assert RRF_K == 60


def test_rrf_score_formula_matches_definition():
    """单路第 1 名 = 1/(60+1)，第 2 名 = 1/(60+2)。"""
    from utils import rrf_fuse

    out = dict(rrf_fuse([["A", "B"]], k=60))
    assert abs(out["A"] - 1 / 61) < 1e-12
    assert abs(out["B"] - 1 / 62) < 1e-12


def test_rrf_favors_cross_route_consensus():
    """两路都排第 2 的 C 应压过"一路第 1、另一路查不到"的 A —— 这就是融合的意义。"""
    from utils import rrf_fuse

    fused = rrf_fuse([["A", "C"], ["B", "C"]], k=60)
    order = [i for i, _ in fused]
    assert order[0] == "C"
    assert dict(fused)["C"] > dict(fused)["A"] > 0


def test_rrf_dedupes_ids_across_routes():
    from utils import rrf_fuse

    fused = rrf_fuse([["A", "B"], ["A", "B"]], k=60)
    assert len(fused) == 2
    assert abs(dict(fused)["A"] - 2 / 61) < 1e-12


def test_rrf_empty_routes():
    from utils import rrf_fuse

    assert rrf_fuse([[], []], k=60) == []


# ---------------------------------------------------------------------------
# fusion_score
# ---------------------------------------------------------------------------
def test_fusion_score_original_formula(layer):
    """final = sim × geo + METADATA_BONUS + WATERMARK_BONUS（不封顶前的原式）。"""
    from app.retrieval.service import fusion_score
    from config import METADATA_BONUS, WATERMARK_BONUS

    geo = GeoCheck(inlier_ratio=0.8, matches=40)
    assert abs(fusion_score(0.9, geo) - 0.72) < 1e-6
    assert abs(fusion_score(0.9, geo, meta_bonus=True) - (0.72 + METADATA_BONUS)) < 1e-6
    assert abs(fusion_score(0.9, geo, watermark_hit="getty-1") - (0.72 + WATERMARK_BONUS)) < 1e-6
    both = fusion_score(0.9, geo, meta_bonus=True, watermark_hit="getty-1")
    assert abs(both - (0.72 + METADATA_BONUS + WATERMARK_BONUS)) < 1e-6


def test_fusion_score_zero_geo_kills_similarity():
    """几何一致率 0 → 只剩加分项：构图像但几何对不上，不能作为证据。"""
    from app.retrieval.service import fusion_score

    assert fusion_score(0.99, GeoCheck(inlier_ratio=0.0, matches=0)) == 0.0


def test_fusion_score_clamped_to_one():
    from app.retrieval.service import fusion_score

    assert fusion_score(1.0, GeoCheck(inlier_ratio=1.0, matches=99), meta_bonus=True,
                        watermark_hit="w") == 1.0


def test_fusion_score_ignores_negative_geo():
    from app.retrieval.service import fusion_score

    assert fusion_score(0.9, GeoCheck(inlier_ratio=-0.5, matches=5)) == 0.0


# ---------------------------------------------------------------------------
# 灰色带
# ---------------------------------------------------------------------------
def test_gray_band_bounds():
    from app.retrieval.service import is_gray_band
    from config import GRAY_BAND_HIGH, GRAY_BAND_LOW

    assert (GRAY_BAND_LOW, GRAY_BAND_HIGH) == (0.70, 0.90)
    assert is_gray_band(0.70) and is_gray_band(0.90)      # 闭区间
    assert is_gray_band(0.82)
    assert not is_gray_band(0.6999)
    assert not is_gray_band(0.9001)


# ---------------------------------------------------------------------------
# 定级 + 几何闸门
# ---------------------------------------------------------------------------
def test_geometry_gate_overrides_high_score():
    """分数很高但几何不达标 → 必须 low（裁切/调色相似 ≠ 同一张图）。"""
    from app.retrieval.service import classify_risk
    from config import GEO_INLIER_MIN, GEO_MATCH_MIN

    weak = GeoCheck(inlier_ratio=GEO_INLIER_MIN - 0.01, matches=99)
    assert classify_risk(0.97, weak) == "low"
    thin = GeoCheck(inlier_ratio=0.99, matches=GEO_MATCH_MIN - 1)
    assert classify_risk(0.97, thin) == "low"


def test_classify_risk_levels():
    from app.retrieval.service import classify_risk
    from config import GEO_INLIER_MIN, GEO_MATCH_MIN

    good = GeoCheck(inlier_ratio=GEO_INLIER_MIN + 0.4, matches=GEO_MATCH_MIN + 40)
    assert classify_risk(0.95, good) == "high"     # > 灰带上界
    assert classify_risk(0.80, good) == "mid"      # 灰色带内
    assert classify_risk(0.50, good) == "low"


def test_gray_band_scores_are_mid_not_high():
    """灰色带的存在意义：不直接定高风险，而是交给 Agent 换查法。"""
    from app.retrieval.service import classify_risk, is_gray_band

    good = GeoCheck(inlier_ratio=0.9, matches=60)
    for s in (0.70, 0.75, 0.83, 0.90):
        assert classify_risk(s, good) == "mid"
        assert is_gray_band(s)


def test_dual_recall_returns_two_routes(layer):
    """双路召回必须真的两路都发问（DINO 召回主力 + CLIP 补集），且比对次数如实上报。"""
    from app.retrieval.service import dual_recall
    from config import COLL_CLIP, COLL_DINO

    dino_hits, clip_hits, compared = dual_recall(layer, top_k=5)
    assert {h.collection for h in dino_hits} <= {COLL_DINO}
    assert {h.collection for h in clip_hits} <= {COLL_CLIP}
    # rank 从 1 开始且单调（RRF 只吃有序 id 列表，rank 乱就全错）
    assert [h.rank for h in dino_hits] == list(range(1, len(dino_hits) + 1))
    assert compared == len(dino_hits) + len(clip_hits)
    # 分数降序：向量检索若把顺序颠倒，UI 上"最像的"就不是最像的
    assert all(a.score >= b.score for a, b in zip(dino_hits, dino_hits[1:]))


def test_fuse_ranks_includes_keyword_route(layer):
    from app.retrieval.service import RecallHit  # noqa: F401  可读性
    from app.retrieval.service import fuse_ranks
    from core.contracts import RecallHit as RH

    dino = [RH(element_id="A", collection="sj_dino_element", rank=1),
            RH(element_id="B", collection="sj_dino_element", rank=2)]
    clip = [RH(element_id="C", collection="sj_clip_element", rank=1)]
    two_route = dict(fuse_ranks(dino, clip))
    three_route = dict(fuse_ranks(dino, clip, kw_hits=[("B", 9.0)]))
    # 词账命中给 B 追加一路 → B 的融合分必须严格上升
    assert three_route["B"] > two_route["B"]
    assert set(three_route) == {"A", "B", "C"}


def test_watermark_hit_only_when_candidate_in_word_ledger(layer):
    """水印编号只有在**候选侧词账也命中**时才算证据，不能自说自话。"""
    from app.retrieval.service import _watermark_hit

    assert _watermark_hit(layer, "cand-9", set()) == ""
    assert _watermark_hit(layer, "cand-9", {"cand-1"}) == ""
    assert _watermark_hit(layer, "cand-9", {"cand-9"}) == "getty-1234567"
    assert _watermark_hit(layer, "cand-9", {f"wm:cand-9"}) == "getty-1234567"
    # 本元素没有水印编号 → 任何情况下都不该凭空冒出水印证据
    layer.watermark_no = ""
    assert _watermark_hit(layer, "cand-9", {"cand-9"}) == ""
