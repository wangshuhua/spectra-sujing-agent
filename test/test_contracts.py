# -*- coding: utf-8 -*-
"""层间契约：五类闭集 / CSV 列 / 措辞纪律 / BBox 几何。

契约是这套骨架唯一不能"顺手改"的东西 —— 上下游全靠它对齐（§8）。
"""
from __future__ import annotations


def test_element_categories_closed_set(layer):
    from config import ELEMENT_CATEGORIES
    from core.contracts import ELEMENT_CATEGORIES_CLOSED

    assert tuple(ELEMENT_CATEGORIES_CLOSED) == tuple(ELEMENT_CATEGORIES)
    assert set(layer.categories()) == {"背景图", "人物", "商品", "标识", "水印文字"}
    assert len(ELEMENT_CATEGORIES) == 5


def test_category_literal_rejects_unknown(layer):
    import pytest
    from pydantic import ValidationError

    from core.contracts import ElementLayer

    with pytest.raises(ValidationError):
        ElementLayer(element_id="x", asset_id="a", category="二维码")   # 不在闭集


def test_element_layer_carries_no_pixels(layer):
    """像素只以引用存在（object_key/vector_ref）—— 图谱与向量库都不背字节。"""
    dumped = layer.model_dump()
    assert all("bytes" != type(v).__name__ for v in dumped.values())
    assert layer.rgba_key and layer.mask_key
    for k, v in dumped.items():
        assert not (isinstance(v, (str, bytes)) and len(str(v)) > 4096), f"{k} 疑似塞了原始数据"


def test_csv_columns_cover_evidence_fields(evidence):
    from core.contracts import Evidence

    cols = Evidence.CSV_COLUMNS
    # CSV_COLUMNS 是 ClassVar，不能混进 pydantic 字段（否则每条证据都背一份列名）
    assert "CSV_COLUMNS" not in Evidence.model_fields
    missing = [c for c in cols if c not in Evidence.model_fields]
    assert not missing, f"CSV 列在 Evidence 上不存在：{missing}"
    # final_score 必须由检索算出并落 CSV（曾长期是空列）
    assert "final_score" in cols
    assert evidence.final_score > 0


def test_disclaimer_constant():
    from app.risk.service import DISCLAIMER
    from core.contracts import EVIDENCE_DISCLAIMER

    assert EVIDENCE_DISCLAIMER in DISCLAIMER
    assert "不构成法律意见" in DISCLAIMER


def test_bbox_iou_and_area():
    from core.contracts import BBox

    a = BBox(x=0, y=0, w=10, h=10)
    assert a.area == 100
    assert a.iou(a) == 1.0
    assert abs(a.iou(BBox(x=5, y=0, w=10, h=10)) - 1 / 3) < 1e-9   # 交 50 / 并 150
    assert a.iou(BBox(x=100, y=100, w=10, h=10)) == 0.0    # 不相交
    assert BBox(w=-5, h=5).area == 0.0                     # 负宽高不产生负面积
    assert BBox().iou(BBox(w=3, h=3)) == 0.0               # 零面积不除零


def test_geo_check_and_recall_hit_defaults():
    from core.contracts import GeoCheck, RecallHit, RetrievalResult

    g = GeoCheck()
    assert g.backend == "stub" and g.inlier_ratio == 0.0
    r = RecallHit(element_id="e", collection="sj_dino_element")
    assert r.meta == {}
    res = RetrievalResult(element_id="e")
    assert res.hits == [] and res.agent_used is False and res.in_gray_band is False
