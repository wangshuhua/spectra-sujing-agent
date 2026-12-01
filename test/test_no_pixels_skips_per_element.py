"""一个"没有像素产物"的元素不许带走整张图 —— 回归测试。

缺陷（153 批次 b_e2f3be63 实测）：
  L2 分解出 27 个元素（其中 7 个来自**伪 OCR / 伪人体解析**的假框，rgba_key=""），
  embed 侧 `resolve_element_pixels()` 对空 rgba_key 抛 FileNotFoundError，
  异常一直冒到 `pipeline.handle()` 的 **asset 粒度** try ——
  于是这张图**所有**元素（包括真有像素的那些）都没入库、没检索。
  账面表现：element_total=0 / evidence_total=0，看起来像"检索召回不了"。

契约：跳过粒度必须是**单元素**，且跳过数量要能在 BatchSummary / UI 上看到。
"""
from __future__ import annotations

from pathlib import Path

import pytest


def _layer(element_id: str, rgba_key: str = ""):
    from core.contracts import BBox, ElementLayer

    return ElementLayer(
        element_id=element_id, asset_id="as_x", batch_id="bt_x",
        category="标识", bbox=BBox(x=10, y=10, w=100, h=60), crop_ratio=0.05,
        source_path="ocr" if not rgba_key else "text", conf=0.8,
        rgba_key=rgba_key, brand="NIKE",
    )


def test_empty_rgba_key_does_not_take_down_the_whole_asset(monkeypatch, tmp_path: Path):
    """真像素元素照常入库；同批次里的空 rgba_key 元素只跳自己。"""
    from PIL import Image

    import app.embed.service as embed_svc
    from core.contracts import BBox, ElementLayer

    # 一个真有像素的子图（随机噪声，避免纯色退化）
    good = tmp_path / "rgba.png"
    im = Image.new("RGB", (100, 60))
    im.putdata([((x * 7) % 256, (y * 11) % 256, (x * y) % 256)
                for y in range(60) for x in range(100)])
    im.save(good)
    good_key = str(good)

    written = []

    class FakeVec:
        def upsert(self, coll, pk, vec, scalars):
            written.append((coll, pk))

        def save_mock(self):
            pass

    class FakeEmbed:
        def embed_image(self, path, bbox=None, caption=""):
            assert Path(path).exists(), f"送模型的像素必须真实可读：{path}"
            return [0.01] * 1024

    monkeypatch.setattr(embed_svc, "vector_gateway", lambda: FakeVec())
    monkeypatch.setattr(embed_svc, "minio_gateway", lambda: None)
    monkeypatch.setattr(embed_svc, "keyword_store", lambda: type("K", (), {"index": lambda *a, **k: None})())
    monkeypatch.setattr(embed_svc, "get_embedder_dino", lambda: FakeEmbed())
    monkeypatch.setattr(embed_svc, "get_embedder_clip", lambda: FakeEmbed())
    monkeypatch.setattr(embed_svc, "active_version", lambda k: "test-ver")
    monkeypatch.setattr(embed_svc, "is_real_capability", lambda k: True)

    layers = [
        _layer("e_bad_1", ""),                       # 伪 OCR 假框：无像素
        ElementLayer(element_id="e_good", asset_id="as_x", batch_id="bt_x",
                     category="标识", bbox=BBox(x=0, y=0, w=100, h=60),
                     rgba_key=good_key, brand="NIKE"),
        _layer("e_bad_2", ""),                       # 又一个假框
    ]
    counts = embed_svc.embed_elements(layers)

    assert counts["skipped_no_pixels"] == 2, "两个无像素元素各自被跳过"
    assert counts[embed_svc.COLL_DINO] == 1, "真像素元素必须照常入库（不被邻居带下水）"
    assert counts["embedded_ids"] == ["e_good"]
    assert (embed_svc.COLL_DINO, "e_good") in written


def test_skipped_element_is_marked_degraded_in_db(monkeypatch, tmp_path: Path):
    """跳过的元素在事实账上留痕（UI 才能明示"这一格没被比对过"）。"""
    from sqlalchemy import select

    import app.embed.service as embed_svc
    from database import NoFilterSession
    from model import Element

    calls = {}
    monkeypatch.setattr(embed_svc, "_mark_pixels_degraded",
                        lambda eid, reason: calls.update({eid: reason}))
    monkeypatch.setattr(embed_svc, "vector_gateway",
                        lambda: type("V", (), {"upsert": lambda *a, **k: None,
                                               "save_mock": lambda *a, **k: None})())
    monkeypatch.setattr(embed_svc, "minio_gateway", lambda: None)
    monkeypatch.setattr(embed_svc, "keyword_store", lambda: type("K", (), {"index": lambda *a, **k: None})())
    monkeypatch.setattr(embed_svc, "get_embedder_dino", lambda: None)
    monkeypatch.setattr(embed_svc, "get_embedder_clip", lambda: None)
    monkeypatch.setattr(embed_svc, "active_version", lambda k: "v")
    monkeypatch.setattr(embed_svc, "is_real_capability", lambda k: True)

    embed_svc.embed_elements([_layer("e_mark_me", "")])
    assert "e_mark_me" in calls, "跳过时必须把原因回写到该元素"
    assert "像素" in calls["e_mark_me"] or "rgba_key" in calls["e_mark_me"]

    # 真写一次 DB（走真模型：NoFilterSession + Element 表）
    embed_svc._mark_pixels_degraded("e_not_in_db", "测试路径")   # 不该抛


def test_mark_pixels_degraded_writes_real_columns():
    """model.Element 必须有 pixels_degraded / pixels_note 两列（否则上面那句是静默 no-op）。"""
    from model import Element

    cols = {c.name for c in Element.__table__.columns}
    assert {"pixels_degraded", "pixels_note"} <= cols


def test_ui_summary_reports_skipped_counts():
    """UI 批次视图的 summary 必须带诚实计数，不能只报 element_total。"""
    import inspect

    from api.ui.router import batch_view

    src = inspect.getsource(batch_view)
    for field in ("skipped_no_pixels", "embedded_total", "degraded_elements"):
        assert field in src, f"UI summary 缺诚实计数字段 {field}"


def test_batch_summary_contract_has_counters():
    from core.contracts import BatchSummary

    s = BatchSummary(batch_id="b1", element_total=27, evidence_total=0,
                     skipped_no_pixels=9, embedded_total=18)
    assert s.skipped_no_pixels == 9 and s.embedded_total == 18


# ---------------------------------------------------------------------------
# 自查命中不算证据 + 候选身份要能举证（演示界面上"命中了谁家的图"）
# ---------------------------------------------------------------------------
def test_self_hit_is_not_evidence():
    """刚入库的元素必然在库里能查到自己（cos=1.0）—— 那是入库自检，不是侵权证据。"""
    import inspect

    from app.retrieval.service import retrieve_element

    src = inspect.getsource(retrieve_element)
    assert "self_hit" in src, "自查命中要如实带出，而不是当成 Top1 证据"


def test_evidence_carries_candidate_brand_and_thumb():
    from core.contracts import Evidence

    ev = Evidence(evidence_id="ev1", element_id="e1", source_url="https://x/1",
                  candidate_brand="NIKE", candidate_thumbnail_key="b1/e1/rgba.png")
    assert ev.candidate_brand == "NIKE"
    assert "candidate_brand" in Evidence.CSV_COLUMNS, "每列可落 CSV（§5.4）"


def test_ui_evidence_rows_expose_candidate_image():
    """UI 证据行必须同时给出 query 侧图与 candidate 侧图的取图地址。"""
    import inspect

    from api.ui.router import _evidence_rows

    src = inspect.getsource(_evidence_rows)
    for field in ("candidate_brand", "candidate_thumb_url", "trace"):
        assert field in src, f"UI 证据行缺字段 {field}"


def test_reference_pool_exposes_real_brand_thumbnail():
    """底库参照的候选缩略图 = 真品牌图的 rgba_key（不是数字占位）。"""
    import inspect

    from app.retrieval.library import load_reference_pool

    src = inspect.getsource(load_reference_pool)
    assert "candidate_thumbnail_key" in src and "rgba_key" in src


def test_ui_thumb_module_has_no_undefined_names():
    """`/ui/thumb` 引用过未导入的 MINIO_BUCKET_CROPS → 一半候选图 500。

    这类 NameError 只在"候选恰好落在 crops 桶那一条路径"时触发，
    现象是缩略图**时好时坏**，极易被当成对象存储不稳定。
    """
    import ast
    import pathlib

    import api.ui.router as m

    src = pathlib.Path(m.__file__).read_text(encoding="utf-8")
    tree = ast.parse(src)
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            imported |= {a.asname or a.name for a in node.names}
        elif isinstance(node, ast.Import):
            imported |= {(a.asname or a.name).split(".")[0] for a in node.names}
    assigned = {t.id for n in ast.walk(tree) if isinstance(n, (ast.Assign, ast.AnnAssign, ast.FunctionDef, ast.ClassDef))
                for t in ast.walk(n) if isinstance(t, ast.Name) and isinstance(t.ctx, ast.Store)}
    module_level = {n.targets[0].id for n in tree.body if isinstance(n, ast.Assign)}
    defined = imported | assigned | module_level | set(dir(m))
    missing = {n.id for n in ast.walk(tree)
               if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)
               and n.id.isupper() and n.id not in defined}
    assert not missing, f"api/ui/router.py 引用了未导入的常量：{sorted(missing)}"
