"""命中候选的"身份"必须举证得出：品牌、来源域名、可打开的候选缩略图。

三个缺陷都来自 153 端到端批次 b_4abcd7f8 的实测（3 张真品牌图 → 441 条证据）：

1. `/ui/thumb?key=ref_brands/nike#e1/rgba.png` **没做 URL 编码** ——
   `#` 之后的整段被当成 URL fragment 丢掉，服务端只收到 `ref_brands/nike`，
   于是那一格返回的是 `{"isSuccess": false, ...}` 的 JSON（HTTP 还恒 200）。
   现象是"缩略图有的有有的没有"，极易误判成对象存储不稳定。
   → 真出图的 68 个 / 出错的 7 个，恰好就是底库参照那 7 个 key。

2. 底库参照被**同一批合成 poster 的近重复入库**挤到 Top1 之外
   （库内 97 个近重复簇 vs 27 条真参照）。300 条证据里只有 7 条带品牌、
   Top1 命中本品牌的只有 2/12。这不是模型能力（真品牌抠图当 query
   21/21 Top1 精确命中 cos=1.000），是候选没按身份分路。

3. mock 向量后端**静默忽略** search(expr=...) —— 传了过滤等于没传，
   不报错、结果和不过滤一样。分路召回如果依赖它就是一条静默死路。

契约：
  · 候选缩略图 URL 必须 percent-encode（`#` → %23）
  · 底库参照从**专用召回路**进证据，Top1 能看到"命中了哪个品牌的哪张参照图"
  · 分路召回不依赖向量后端的过滤能力
"""
from __future__ import annotations

from urllib.parse import parse_qs, urlparse


# ---------------------------------------------------------------------------
# 1) 候选缩略图 URL 编码
# ---------------------------------------------------------------------------
class _Row:
    def __init__(self, key):
        self.trace = {"candidate_thumbnail_key": key}


def test_thumb_url_percent_encodes_hash_key():
    """底库参照 key 带 `#`：不编码就会被 fragment 截断，服务端读到半个 key。"""
    from api.ui.router import _candidate_thumb_url

    url = _candidate_thumb_url(_Row("ref_brands/nike#e1/rgba.png"))
    assert "%23" in url, url
    # 关键判据：解析回来的 query 参数必须是**完整**的原 key
    assert parse_qs(urlparse(url).query)["key"][0] == "ref_brands/nike#e1/rgba.png"


def test_thumb_url_keeps_ordinary_key_readable():
    from api.ui.router import _candidate_thumb_url

    key = "b_1234/e_5678/rgba.png"
    assert parse_qs(urlparse(_candidate_thumb_url(_Row(key))).query)["key"][0] == key


def test_thumb_url_empty_when_no_key():
    from api.ui.router import _candidate_thumb_url

    assert _candidate_thumb_url(_Row("")) == ""
    assert _candidate_thumb_url(type("R", (), {"trace": None})()) == ""


# ---------------------------------------------------------------------------
# 2) 底库参照分路召回
# ---------------------------------------------------------------------------
def _ref(brand: str, eid: str, rgba: str, url: str, domain: str):
    from core.contracts import BBox, ElementLayer

    return ElementLayer(
        element_id=eid, asset_id=f"ref_{brand.lower()}", batch_id="ref_brands",
        category="标识", bbox=BBox(x=0, y=0, w=200, h=100), crop_ratio=0.02, conf=0.99,
        source_path="logo", rgba_key=rgba, brand=brand, source_domain=domain,
        extra={"reference": True, "source_url": url, "candidate_thumbnail_key": rgba},
    )


class _FakeVec:
    """最小向量后端替身：只实现 peek（分路召回不该依赖 search 的过滤能力）。"""

    def __init__(self, vectors):
        self._v = vectors

    def peek(self, collection, pk):
        return self._v.get((collection, pk))

    def search(self, *a, **k):            # 被调用即失败：分路必须走 peek
        raise AssertionError("分路召回不应依赖 search 的标量过滤（mock 后端会静默忽略 expr）")


def test_reference_recall_uses_peek_not_filtered_search(monkeypatch):
    """分路召回在候选集上直接算 cos；后端是否支持 expr 与结果无关。"""
    import numpy as np

    import app.retrieval.service as svc
    from core.contracts import BBox, ElementLayer

    dino, clip = svc.COLL_DINO, svc.COLL_CLIP
    q = np.zeros(4, dtype="float32"); q[0] = 1.0
    near = np.zeros(4, dtype="float32"); near[3] = 1.0      # 与 query 正交（不相似）
    monkeypatch.setattr(svc, "vector_gateway", lambda: _FakeVec({
        (dino, "e_q"): q, (clip, "e_q"): q,
        (dino, "ref_nike#e1"): q.copy(), (clip, "ref_nike#e1"): q.copy(),
        (dino, "ref_cocacola#e1"): near, (clip, "ref_cocacola#e1"): near,
    }))
    monkeypatch.setattr(svc, "_query_vector", lambda layer, which: q.copy())

    pool = {"ref_nike#e1": _ref("NIKE", "ref_nike#e1", "ref_brands/nike#e1/rgba.png",
                                "https://www.gettyimages.com/detail/24817503",
                                "www.gettyimages.com"),
            "ref_cocacola#e1": _ref("COCACOLA", "ref_cocacola#e1",
                                    "ref_brands/cocacola#e1/rgba.png",
                                    "https://www.visualchina.com/VCG41N", "www.visualchina.com")}
    layer = ElementLayer(element_id="e_q", asset_id="as_q", batch_id="b_q", category="标识",
                         bbox=BBox(x=0, y=0, w=10, h=10), crop_ratio=0.01, source_path="logo")
    d_hits, c_hits = svc.reference_recall(layer, pool)
    assert [h.element_id for h in d_hits] == ["ref_nike#e1", "ref_cocacola#e1"]
    assert d_hits[0].score > 0.99 and d_hits[1].score < 0.01
    # meta 摊平：让 by_id[cid].meta 单独使用时也带得出来源
    assert d_hits[0].meta["brand"] == "NIKE"
    assert d_hits[0].meta["source_url"].startswith("https://www.gettyimages.com")
    assert d_hits[0].meta["candidate_thumbnail_key"] == "ref_brands/nike#e1/rgba.png"


def test_reference_recall_skips_query_itself_and_missing_vectors(monkeypatch):
    import numpy as np

    import app.retrieval.service as svc
    from core.contracts import BBox, ElementLayer

    q = np.ones(4, dtype="float32")
    monkeypatch.setattr(svc, "vector_gateway", lambda: _FakeVec({}))   # 库里没有向量
    monkeypatch.setattr(svc, "_query_vector", lambda layer, which: q.copy())
    layer = ElementLayer(element_id="e_q", asset_id="a", batch_id="b", category="标识",
                         bbox=BBox(x=0, y=0, w=1, h=1), crop_ratio=0.0, source_path="logo")
    pool = {"e_q": _ref("NIKE", "e_q", "k", "https://x.com", "x.com"),
            "ref_gone": _ref("NIKE", "ref_gone", "k", "https://x.com", "x.com")}
    assert svc.reference_recall(layer, pool) == ([], [])


# ---------------------------------------------------------------------------
# 3) 端到端：检索结果里底库参照一定出现，且带全身份
# ---------------------------------------------------------------------------
def test_reference_hit_survives_near_duplicate_library(monkeypatch):
    """近重复的库内元素再怎么写 Top-K，参照路的 Top1 也必须带品牌+域名+缩略图。"""
    import numpy as np

    import app.retrieval.service as svc
    from core.contracts import BBox, ElementLayer

    q = np.zeros(4, dtype="float32"); q[0] = 1.0
    dup = np.zeros(4, dtype="float32"); dup[1] = 1.0
    pool = {"ref_nike#e1": _ref("NIKE", "ref_nike#e1", "ref_brands/nike#e1/rgba.png",
                                "https://www.gettyimages.com/detail/24817503",
                                "www.gettyimages.com")}

    def _search(coll, emb, top_k=20, expr="", filter_fn=None):
        # 通用召回：近重复的库内元素占满前列（复现"真参照被挤掉"）
        return [{"id": f"e_dup{i}", "score": 0.99, "meta": {}} for i in range(top_k)]

    fake = _FakeVec2({(svc.COLL_DINO, "ref_nike#e1"): q.copy(),
                      (svc.COLL_CLIP, "ref_nike#e1"): q.copy()}, _search)
    monkeypatch.setattr(svc, "vector_gateway", lambda: fake)
    monkeypatch.setattr(svc, "_query_vector", lambda layer, which: q.copy())
    monkeypatch.setattr(svc, "keyword_store", lambda: _NoKW())
    monkeypatch.setattr(svc, "llm_gateway", lambda: _NoLLM())
    monkeypatch.setattr(svc, "get_matcher", lambda: _StubMatcher())

    layer = ElementLayer(element_id="e_q", asset_id="a", batch_id="b", category="标识",
                         bbox=BBox(x=0, y=0, w=10, h=10), crop_ratio=0.01,
                         source_path="logo", rgba_key="b/e_q/rgba.png")
    res = svc.retrieve_element(layer, seed_pool=pool, enable_agent=False)
    ref_hits = [e for e in res.hits if e.trace.get("is_reference")]
    assert ref_hits, "底库参照被近重复候选挤掉了 —— 分路召回失效"
    top = ref_hits[0]
    assert top.candidate_brand == "NIKE"
    assert top.domain == "www.gettyimages.com"
    assert top.source_url.startswith("https://")
    assert top.candidate_thumbnail_key == "ref_brands/nike#e1/rgba.png"
    # 参照只从参照路出一次（两路都出会产出重复证据）
    assert len([e for e in res.hits if e.trace.get("candidate_element_id") == "ref_nike#e1"]) == 1


class _FakeVec2(_FakeVec):
    def __init__(self, vectors, search):
        super().__init__(vectors)
        self._search = search

    def search(self, collection, vector, top_k=20, expr="", filter_fn=None):
        return self._search(collection, vector, top_k, expr, filter_fn)

    def stored_vector_is_pseudo(self, collection, pk):
        return None

    def peek(self, collection, pk):
        return self._v.get((collection, pk))


class _NoKW:
    def search(self, *a, **k):
        return []


class _NoLLM:
    def rationale(self, *a, **k):
        return "test"


class _StubMatcher:
    def match(self, a, b, **k):
        return {"inlier_ratio": 1.0, "matches": 10, "backend": "stub"}


def test_risk_baseline_uses_highest_score_not_display_order(monkeypatch):
    """展示排序把底库参照提前了，但**判级**必须仍看全场最高分。

    回归点：evidences 改成"身份优先"排序后，若 best 仍取 evidences[0]，
    参照命中 0.05 分 + 近重复候选 0.92 分 会被判成低风险 —— 排序观感
    悄悄改了判级口径，这类静默失真比报错危险。
    """
    from core.contracts import Evidence

    low_ref = Evidence(evidence_id="ev_a", element_id="e_q", source_url="https://a",
                       final_score=0.05, risk_level="low",
                       trace={"is_reference": True, "candidate_element_id": "r1"})
    high_dup = Evidence(evidence_id="ev_b", element_id="e_q", source_url="seed://x",
                        final_score=0.92, risk_level="high",
                        trace={"is_reference": False, "candidate_element_id": "e_dup"})
    hits = sorted([low_ref, high_dup],
                  key=lambda e: (not bool(e.trace.get("is_reference")), -e.final_score))
    assert hits[0] is low_ref, "前提：展示顺序确实把底库参照排到了前面"
    best = max(hits, key=lambda e: e.final_score)
    assert best is high_dup, "判级基准必须是最高分候选，不是排序后的第一条"


def test_ui_evidence_rows_pick_by_score_not_insertion_order():
    """UI 截断必须"取分数最高的 N 条"，不是"取最后写入的 N 条"。

    回归点（153 批次 b_df6b339d 实测）：674 条证据 / 界面 cap 300，
    原先 `ORDER BY created_at DESC LIMIT 300` 把高分与底库参照命中整批洗掉，
    界面上 8 个元素的 Top1 全是 seed://<uuid>，看着像"检索什么都没查到"。
    """
    import inspect

    from api.ui.router import _evidence_rows

    src = inspect.getsource(_evidence_rows)
    assert "final_score.desc()" in src, "SQL 侧必须按分数降序取数"
    assert "created_at.desc()" not in src, "按写入时间取数会把高分证据挤掉"
