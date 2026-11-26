# -*- coding: utf-8 -*-
"""pytest 共用夹具。

关键：测试跑在**零外部依赖**下（config 自动回退 SQLite + mock 向量/图库/对象存储），
与 scripts/02 冒烟同一套前提 —— 这样 CI 不需要起任何中间件。
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

BASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE_DIR))


@pytest.fixture(scope="session", autouse=True)
def _boot():
    """建表 + 模型注册表（等价于 FastAPI startup 的最小集）。"""
    from database import init_db
    from app.embed.service import ensure_model_registry

    init_db()
    ensure_model_registry()
    yield


@pytest.fixture
def layer():
    """一个可复用的"标识"类元素（灰色带用例的公共输入）。"""
    from core.contracts import BBox, ElementLayer

    return ElementLayer(
        element_id="el-test-001", asset_id="as-test-001", batch_id="bt-test-001",
        category="标识", bbox=BBox(x=10, y=20, w=120, h=80), crop_ratio=0.08,
        source_path="logo", conf=0.81,
        rgba_key="sj-elements/el-test-001/rgba.png", mask_key="sj-elements/el-test-001/mask.png",
        brand="AURORA", source_domain="gettyimages.com", is_copyright_stock=True,
        license_status="unknown", watermark_no="getty-1234567",
        ocr_text="AURORA 夏季促销", description="圆形字标商标",
    )


@pytest.fixture
def evidence():
    from core.contracts import Evidence

    return Evidence(
        evidence_id="ev-test-001", element_id="el-test-001",
        source_url="https://www.gettyimages.com/detail/1234567",
        domain="gettyimages.com", domain_type="copyright_stock",
        sim_global=0.82, geo_inlier_ratio=0.71, feat_matches=48,
        watermark_hit="getty-1234567", final_score=0.79, risk_level="mid",
        rationale="相似度 0.82，几何一致率 0.71，不构成法律意见",
    )
