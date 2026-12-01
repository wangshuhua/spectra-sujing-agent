"""向量来源（伪/真）不可串味 —— 回归测试。

背景（真踩到的缺陷）：接了真双塔之后，库里存真向量，但 _query_vector 仍按
"layer 上有伪指纹就复用伪向量"走，于是拿真向量查伪向量，相似度恒 ~0，
表现为"换了真模型后全员不命中"，极易被误判成模型召回能力差。
判据必须是**库里那条向量本身是不是伪的**，而不是本次运行的配置开关。
"""
from __future__ import annotations

import numpy as np

from config import VECTOR_DIM
from core.models.base import PSEUDO_MARKER_VALUE, can_reuse_stub_query, pseudo_vector


def test_pseudo_vector_carries_marker():
    """标记维独立成立，且**整向量不再是单位向量** —— 长度 dim+1 本身就是来源标记。

    注意这里刻意断言范数 >1：标记不能靠"占用前 dim 维的某个值"实现，
    否则它在点积里贡献恒定 0.9²=0.81 的地板，任意两条伪向量都"很像"，
    相似性语义直接失效（第一版错在此，见 base.pseudo_vector_vtag 注释）。
    """
    v = np.asarray(pseudo_vector("any-fingerprint", VECTOR_DIM), "float32")
    assert len(v) == VECTOR_DIM + 1
    assert abs(float(v[-1])) >= PSEUDO_MARKER_VALUE * 0.5
    assert abs(float(np.linalg.norm(v[:VECTOR_DIM])) - 1.0) < 1e-5   # 前 dim 维单位化
    assert float(np.linalg.norm(v)) > 1.0                            # 标记维是额外维度


def test_pseudo_vector_is_still_deterministic():
    a = pseudo_vector("fp-x", VECTOR_DIM)
    b = pseudo_vector("fp-x", VECTOR_DIM)
    assert a == b, "伪向量必须可复现，否则冒烟测试不可比对"


def test_real_looking_vector_is_not_mistaken_for_pseudo():
    """真模型输出（最后一维不可能钉在标记值上）必须判为"非伪"。"""
    rng = np.random.default_rng(20261201)
    real = rng.standard_normal(VECTOR_DIM).astype("float32")
    real /= np.linalg.norm(real)
    assert can_reuse_stub_query(real.tolist()) is False
    assert can_reuse_stub_query(pseudo_vector("fp-y", VECTOR_DIM)) is True


def test_pseudo_and_real_are_near_orthogonal():
    """这正是串味的杀伤力来源：伪/真向量相似度 ~0，所以绝不允许混用。"""
    rng = np.random.default_rng(7)
    real = rng.standard_normal(VECTOR_DIM).astype("float32")
    real /= np.linalg.norm(real)
    p = np.asarray(pseudo_vector("fp-z", VECTOR_DIM), "float32")[:VECTOR_DIM]
    assert abs(float(p @ real)) < 0.2


def test_peek_falls_back_silently_on_unknown_pk():
    from core.storage import vector_gateway

    assert vector_gateway().peek("sj_dino_element", "not-exists-element") is None


def _cos_body(a, b) -> float:
    """相似度只算前 VECTOR_DIM 维：第 dim+1 维是来源标记，不参与相似性比较。"""
    x = np.asarray(a, "float32")[:VECTOR_DIM]
    y = np.asarray(b, "float32")[:VECTOR_DIM]
    return float(x @ y)


def test_pseudo_vector_body_is_unit():
    """**自相似度必须为 1**（这条锁死上一版的真缺陷）。

    上一版把归一化后的 body 又乘了 sqrt(1−标记²)=0.4359，
    于是 sim(x,x)=0.4359²=0.19 —— 冒烟里"同一元素自查 top1"根本不成立，
    但因为没人断言过绝对值，缺陷一路活到了接真双塔之后才暴露。
    """
    x = pseudo_vector("nike|posters/nike_e1.png|0.1,0.1,0.2,0.3|logo", VECTOR_DIM)
    assert len(x) == VECTOR_DIM + 1
    body = np.asarray(x, "float32")[:VECTOR_DIM]
    assert abs(float(np.linalg.norm(body)) - 1.0) < 1e-5
    assert abs(_cos_body(x, x) - 1.0) < 1e-5


def test_pseudo_vector_prefix_signal_is_monotone():
    """公共前缀 4→32 字符，相似度严格单调上升；长度上限处 ≈1。"""
    stem = "abcdefghij" * 6
    curve = []
    for k in (0, 4, 8, 16, 24, 32):
        if k == 0:
            a, b = "ZZZZZZZZ0|AAAA", "QQQQQQQQ1|BBBB"
        else:
            a, b = stem[:k] + "|AAAA", stem[:k] + "|BBBB"
        curve.append(_cos_body(pseudo_vector(a, VECTOR_DIM), pseudo_vector(b, VECTOR_DIM)))
    assert all(curve[i] < curve[i + 1] for i in range(len(curve) - 1)), curve
    assert curve[-1] > 0.85, curve            # 公共前缀拉满 → 近同一向量
    assert curve[2] > 0.2, curve              # 8 字符公共前缀已有可用信号
    assert curve[0] < 0.15, curve             # 无公共前缀 → 不该看起来像同源


def test_unrelated_pseudo_vectors_stay_low():
    """无关指纹两两相似度均值/上尾都要压住，否则"同源排前面"是假象。"""
    sims = [_cos_body(pseudo_vector(f"alpha-{i}", VECTOR_DIM),
                      pseudo_vector(f"beta-{i * 7919}x", VECTOR_DIM)) for i in range(600)]
    arr = np.asarray(sims)
    assert abs(float(arr.mean())) < 0.10, arr.mean()
    assert float(np.quantile(arr, 0.99)) < 0.40, np.quantile(arr, 0.99)


# ---------------------------------------------------------------------------
# 伪向量必须能真的走通"入库 → 检索"，且入库后维度契约不变
# ---------------------------------------------------------------------------
def test_pseudo_vector_roundtrips_through_vector_gateway():
    """伪向量的存在意义就是让骨架在零权重下也能跑通入库+检索。

    两个容易回归的点，都真踩过：
    1. 标记维多出来的第 1025 维被 upsert 的维度校验挡住 → 冒烟全程"向量入库失败"；
    2. 标记维被**当成向量的一部分存进库** → 索引维度与 schema 不一致。
    所以这里断言：写进去成功，且库里那条**恰好 1024 维**。
    """
    from core.storage import vector_gateway

    coll = "sj_dino_element"
    pk = "el-provenance-roundtrip"
    vec = pseudo_vector("roundtrip-fp", VECTOR_DIM)
    gateway = vector_gateway()
    try:
        gateway.upsert(coll, pk, vec, {"brand": "PROV"})
        stored = gateway.peek(coll, pk)
        assert stored is not None
        assert len(stored) == VECTOR_DIM, "标记维不得入库（索引 schema 锁 1024）"
        hits = gateway.search(coll, vec, top_k=5)
        assert hits and hits[0]["id"] == pk, f"同一向量自查必须 top1，实际 {hits[:3]}"
    finally:
        gateway.delete(coll, pk)
        gateway.save_mock()


def _write_crop(key: str, w: int, h: int) -> None:
    """在 mock 对象存储里放一张真实子图，让"送模型"这条路能真跑通。"""
    from PIL import Image

    from config import MINIO_BUCKET_ELEMENTS
    from core.storage import minio_gateway

    store = minio_gateway()
    if store._client is not None:
        return
    target = store.mock_root / MINIO_BUCKET_ELEMENTS / key
    target.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGBA", (w, h), (10, 200, 120, 255)).save(target)


def test_query_vector_follows_stored_provenance_not_config(monkeypatch):
    """判据是"库里那条向量是不是伪的"，不是本次运行的配置开关。

    这是接真双塔后暴露的缺陷：库里已换成真向量，但 `_query_vector` 只看
    运行时开关/指纹是否存在，仍旧用伪指纹当查询向量 → 相似度恒 ~0，
    表现为"换了真模型后全员不命中"，极易误判成模型召回差。
    """
    from app.retrieval import service as rs
    from core.contracts import BBox, ElementLayer
    from core.storage import vector_gateway

    coll = "sj_dino_element"
    pk = "el-provenance-query"
    layer = ElementLayer(
        element_id=pk, asset_id="as-p", batch_id="bt-p", category="标识",
        bbox=BBox(x=1, y=1, w=10, h=10), crop_ratio=0.05, source_path="logo", conf=0.7,
        rgba_key="sj-elements/prov/rgba.png", mask_key="sj-elements/prov/mask.png",
        dino_fingerprint="deadbeef-deadbeef", clip_fingerprint="deadbeef-deadbeef",
    )
    gateway = vector_gateway()
    # 库里是真向量时，_query_vector 会**真的去读像素**送 embedder。
    # 所以这条用例必须有真实子图产物 —— 否则失败原因会变成"产物缺失"，
    # 掩盖掉本用例要验的判源逻辑（这正是加 resolve_element_pixels 严格化之后
    # 暴露出来的：以前 key 被当路径静默传下去，反而把缺产物这件事藏住了）。
    _write_crop(layer.rgba_key, 64, 64)

    class _RealFake:
        name = "fake-real-dino"

        def embed_image(self, image_path, bbox=None):
            rng = np.random.default_rng(42)
            v = rng.standard_normal(VECTOR_DIM).astype("float32")
            return (v / np.linalg.norm(v)).tolist()

    from core.models import registry as reg

    monkeypatch.setattr(reg, "get_embedder_dino", lambda: _RealFake())
    # 刻意把开关打成 stub：库里若是真向量也必须重算真值，不看开关。
    # （`_query_vector` 现在**调用时**取 config/registry —— 早前它在模块期
    #  `from config import is_real_capability` 绑死，这里打补丁就完全不生效。）
    import config as cfg

    monkeypatch.setattr(cfg, "is_real_capability", lambda key: False)
    try:
        gateway.upsert(coll, pk, pseudo_vector("deadbeef-deadbeef", VECTOR_DIM), {})
        q_pseudo = rs._query_vector(layer, "dino")
        # 库里是伪向量 → 查询复用同一条伪向量（这是"自查 top1"冒烟断言的前提）
        assert _cos_body(q_pseudo, pseudo_vector("deadbeef-deadbeef", VECTOR_DIM)) > 0.999

        real_v = np.random.default_rng(42).standard_normal(VECTOR_DIM).astype("float32")
        real_v /= np.linalg.norm(real_v)
        gateway.upsert(coll, pk, real_v.tolist(), {})
        q_real = rs._query_vector(layer, "dino")
        assert len(q_real) == VECTOR_DIM, "库里是真向量 → 查询必须重算真值，不得复用伪指纹"
        assert abs(float(np.asarray(q_real) @ real_v)) > 0.99
    finally:
        gateway.delete(coll, pk)
        gateway.save_mock()
