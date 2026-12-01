"""底库候选池：证据必须带**可核对的真实来源**，不是一串 seed://<id>。

缺陷（153 上暴露）：retrieve_batch 的候选元数据只有 seed_pool 一个来源，
而流水线从不传 → cand_layer 恒为 {} → 每条证据
    source_url = "seed://e_xxxx"、domain = ""
库里 27 条带真实图库来源（gettyimages / shutterstock / visualchina）的品牌参照
在检索结果里一条都体现不出来。表现是"检索能出分但没有来源"，
很容易被误判成"模型召回差"，实际是候选池空 + 字段读取只认 dict 形态。
"""
from __future__ import annotations

from core.contracts import BBox, ElementLayer
from app.retrieval.service import _cand_field


def _layer() -> ElementLayer:
    return ElementLayer(
        element_id="ref_brands_nike#e1", asset_id="ref_nike", batch_id="ref_brands",
        category="标识", bbox=BBox(x=0, y=0, w=268, h=115), crop_ratio=0.02,
        conf=0.99, source_path="logo",
        rgba_key="ref_brands/nike_e1/rgba.png",
        brand="NIKE", source_domain="gettyimages.com",
        extra={"reference": True,
               "source_url": "https://www.gettyimages.com/detail/24817503"},
    )


def test_cand_field_reads_element_layer():
    """ElementLayer 形态的来源/域名必须读得到（早前只判 dict → 恒空）。"""
    lay = _layer()
    assert _cand_field(lay, "source_url") == "https://www.gettyimages.com/detail/24817503"
    assert _cand_field(lay, "source_domain") == "gettyimages.com"
    assert _cand_field(lay, "brand") == "NIKE"


def test_cand_field_reads_dict_and_junk():
    assert _cand_field({"source_url": "https://a.com"}, "source_url") == "https://a.com"
    assert _cand_field({}, "source_url") == ""
    assert _cand_field(None, "source_url") == ""
    assert _cand_field("不是候选对象", "source_url") == ""


def test_load_reference_pool_returns_empty_without_seed(monkeypatch, tmp_path):
    """底库没数据时明确返回 {} 并告警，而不是抛异常打断批次。"""
    import app.retrieval.library as lib

    monkeypatch.setattr(lib, "NoFilterSession", lambda: _NoRows())
    assert lib.load_reference_pool() == {}


class _Result:
    def all(self):
        return []


class _NoRows:
    """最小 Session 替身：底库一行都没有。"""

    def scalars(self, *a, **k):
        return _Result()

    def close(self):
        pass


def test_mock_vector_meta_survives_reload(tmp_path, monkeypatch):
    """标量 meta 必须随向量落盘 —— 跨进程/重启后仍能给出可核对来源。

    回归：save_mock 早前只写 pks/vecs/pseudo，brand/source_domain/source_url
    随进程退出丢失。底库脚本写、app 容器读，于是证据侧永远拿不到来源，
    按 batch_id/category 的过滤检索也会静默返回空。
    """
    import numpy as np

    from config import COLL_DINO, VECTOR_DIM
    import core.storage.milvus_client as mc

    root = tmp_path / "milvus"
    monkeypatch.setattr(mc, "MILVUS_MOCK_DIR", str(root))
    first = mc.VectorGateway()
    vec = [0.0] * VECTOR_DIM
    vec[0] = 1.0
    first.upsert(COLL_DINO, "ref_brands_nike#e1", vec,
                 {"brand": "NIKE", "source_domain": "gettyimages.com",
                  "source_url": "https://www.gettyimages.com/detail/24817503",
                  "category": "标识", "batch_id": "ref_brands"})
    first.save_mock()

    second = mc.VectorGateway(mock_root=root)     # 新进程口径
    hits = second.search(COLL_DINO, vec, top_k=5)
    assert hits and hits[0]["id"] == "ref_brands_nike#e1"
    meta = hits[0]["meta"]
    assert meta.get("source_url") == "https://www.gettyimages.com/detail/24817503", meta
    assert meta.get("source_domain") == "gettyimages.com"
    # filter_fn 依赖 meta：丢了就会静默空召回
    by_batch = second.search(COLL_DINO, vec, top_k=5,
                             filter_fn=lambda m: m.get("batch_id") == "ref_brands")
    assert [h["id"] for h in by_batch] == ["ref_brands_nike#e1"]
    assert np.isfinite(np.asarray(second.peek(COLL_DINO, "ref_brands_nike#e1"))).all()
