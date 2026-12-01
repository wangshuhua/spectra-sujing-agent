"""检测器必须**看像素** —— 回归测试（153 上"检索召不回真品牌"的真根因）。

缺陷链（每一步都不报错，所以最难查）：
  StubGroundingDINO.detect 完全不看图，只按 prompt 顺序 + 哈希抖动划确定性假框。
  对 logo_nike.png（1400×1000，真 logo 在 x≈925..1250 / y≈115..280）：
      假框 (952,40,392,40) 与 (58,846,124,89) 两块区域 uniqRGB = 1（纯白）
  → 元素子图纯白（render_rgba_png 忠实裁了原图，那里就是白的，不是它的锅）
  → 真 DINOv2 对纯白子图给出高度相似的向量，真品牌参照 cos 只有 0.17，进不了 top-K
  → 几何校验 inlier=0 → final_score 恒 0 → 整批 risk=low
  同一张图真 Grounding DINO：`brand logo` → [925,115,1250,280] score 0.56。

所以：这一路必须能换成真服务，且真服务不可用时**显式失败**，不静默回落假框。
"""
from __future__ import annotations

import pytest
from PIL import Image


# ---------------------------------------------------------------- phrase 归类
@pytest.mark.parametrize("phrase,expect", [
    ("brand logo", "标识"),
    ("trademark", "标识"),
    ("watermark text", "水印文字"),
    ("brand logo watermark", "水印文字"),   # 复合短语归水印，不误判成标识
    ("person", "人物"),
    ("product object", "商品"),
    ("background scene", "背景图"),
    ("", "商品"),                            # 未知物体归中性类目，不编造"标识"
])
def test_phrase_to_category(phrase, expect):
    from core.models.http_vision import phrase_to_category

    assert phrase_to_category(phrase) == expect


# ---------------------------------------------------------------- detect 契约
class _Resp:
    def __init__(self, status_code=200, payload=None, content=b"", ct="application/json"):
        self.status_code = status_code
        self._payload = payload or {}
        self.content = content
        self.headers = {"content-type": ct}

    def json(self):
        return self._payload


def test_detect_maps_xyxy_to_xywh_and_category(monkeypatch, tmp_path):
    import core.models.http_vision as hv

    src = tmp_path / "logo_nike.png"
    Image.new("RGB", (40, 40), (10, 20, 30)).save(src)
    captured = {}

    def fake_post(url, files=None, data=None, timeout=None):
        captured["url"] = url
        captured["data"] = data or {}
        return _Resp(payload={
            "detections": [
                {"bbox_xyxy": [925.3, 115.2, 1250.0, 279.9], "score": 0.5602,
                 "phrase": "brand logo", "area_ratio": 0.038},
                {"bbox_xyxy": [416.3, 120.8, 825.1, 156.2], "score": 0.3399,
                 "phrase": "watermark text", "area_ratio": 0.010},
                {"bbox_xyxy": [10.0, 10.0, 11.0, 60.0], "score": 0.9,
                 "phrase": "brand logo", "area_ratio": 0.0},   # 退化框（w=1）必须丢弃
            ],
            "image_size": [1400, 1000],
        })

    monkeypatch.setattr(hv.requests, "post", fake_post)
    det = hv.HttpGroundingDINO("http://x:8091")
    out = det.detect(str(src), ["brand logo trademark", "watermark text overlay"],
                     width=1400, height=1000)

    assert captured["data"]["caption"] == "brand logo trademark . watermark text overlay"
    assert len(out) == 2, "w<=2 的退化框不该进元素账"
    top = out[0]
    assert top["category"] == "标识"
    assert top["bbox"]["x"] == pytest.approx(925.3)
    assert top["bbox"]["w"] == pytest.approx(1250.0 - 925.3, abs=0.01)
    assert top["bbox"]["h"] == pytest.approx(279.9 - 115.2, abs=0.01)
    assert out[1]["category"] == "水印文字"
    assert [d["conf"] for d in out] == sorted([d["conf"] for d in out], reverse=True)


def test_detect_raises_on_service_error(monkeypatch):
    """真服务不可用 → 抛错。静默回落 stub 会把假框混进真结果，比挂掉更糟。"""
    import core.models.http_vision as hv

    def boom(url, **kw):
        raise hv.requests.RequestException("connection refused")

    monkeypatch.setattr(hv.requests, "post", boom)
    with pytest.raises(hv.VisionServiceError):
        hv.HttpGroundingDINO("http://x:8091").detect("a.png", ["brand logo"])


def test_missing_pixels_raises_not_fabricates():
    import core.models.http_vision as hv

    with pytest.raises(hv.VisionServiceError):
        hv._read_bytes("/definitely/not/a/file.png")


# ---------------------------------------------------------------- registry 接线
def test_registry_uses_real_clients_when_configured(monkeypatch):
    import importlib

    import core.models.registry as reg

    monkeypatch.setattr(reg, "DETECTOR_USE_REAL", True)
    monkeypatch.setattr(reg, "DETECTOR_BASE", "http://10.0.40.153:8091")
    monkeypatch.setattr(reg, "SEGMENTER_USE_REAL", True)
    monkeypatch.setattr(reg, "SEGMENTER_BASE", "http://10.0.40.153:8090")
    reg.get_detector.cache_clear()
    reg.get_segmenter.cache_clear()
    try:
        assert "real" in reg.get_detector().name
        assert "real" in reg.get_segmenter().name
    finally:
        reg.get_detector.cache_clear()
        reg.get_segmenter.cache_clear()


def test_capability_bits_report_detector_and_segmenter(monkeypatch):
    import config as cfg

    monkeypatch.setattr(cfg, "DETECTOR_USE_REAL", True)
    monkeypatch.setattr(cfg, "DETECTOR_BASE", "http://x:8091")
    monkeypatch.setattr(cfg, "SEGMENTER_USE_REAL", False)
    monkeypatch.setattr(cfg, "SEGMENTER_BASE", "")
    assert cfg.is_real_capability("detector") is True
    assert cfg.is_real_capability("segmenter") is False


# ---------------------------------------------------------------- SAM2 契约
def test_sam2_prefers_mask_bbox_over_prompt_bbox(monkeypatch, tmp_path):
    """送 embedding 的子图按 **mask 外接框** 裁，不是提示框。

    提示框比真轮廓大一圈 → 背景进向量 → 相似度被稀释。
    """
    import core.models.http_vision as hv

    def fake_post(url, files=None, data=None, timeout=None):
        return _Resp(payload={"elements": [{
            "prompt_index": 0, "mask_conf": 0.98, "mask_key": "m.png", "rgba_key": "r.png",
            "mask_rle": {"shape": [1000, 1400], "kind": "mask_binary", "feather_px": 3,
                         "area_ratio": 0.035},
            "bbox_prompt": {"x": 925.3, "y": 115.2, "w": 324.7, "h": 164.7},
            "bbox_mask": {"x": 929.0, "y": 121.0, "w": 317.0, "h": 156.0},
            "bbox_agreement": 0.9183,
        }], "summary": {"device": "cuda"}})

    src = tmp_path / "logo_nike.png"
    Image.new("RGB", (40, 40), (10, 20, 30)).save(src)

    monkeypatch.setattr(hv.requests, "post", fake_post)
    seg = hv.HttpSAM2("http://x:8090")
    prompts = [{"bbox": {"x": 925.3, "y": 115.2, "w": 324.7, "h": 164.7},
                "conf": 0.56, "category": "标识"}]
    out = seg.segment(str(src), prompts, width=1400, height=1000)
    assert len(out) == 1
    assert out[0]["bbox"] == {"x": 929.0, "y": 121.0, "w": 317.0, "h": 156.0}
    assert out[0]["mask_conf"] == pytest.approx(0.98)
    assert out[0]["segmenter"] == "sam2_hiera_base_plus(real)"


def test_sam2_rgba_never_falls_back_to_solid_color(monkeypatch):
    """取不到真 rgba 产物时**显式失败**，不画纯色 —— 纯色子图会让双塔向量塌缩。"""
    import core.models.http_vision as hv

    monkeypatch.setattr(hv.requests, "get",
                        lambda url, timeout=None: _Resp(status_code=404, content=b""))
    seg = hv.HttpSAM2("http://x:8090")
    with pytest.raises(hv.VisionServiceError):
        seg.render_rgba_png({"rgba_key": "", "bbox": {"x": 0, "y": 0, "w": 40, "h": 40}},
                            "/tmp/should_not_exist_rgba.png")


# ---------------------------------------------------------------------------
# 整图背景框不许进元素账（153 实测：背景框 conf 高于真 logo 框）
# ---------------------------------------------------------------------------
def test_full_frame_background_box_is_dropped(monkeypatch):
    """`background scene` 这类铺满全图的框必须被丢弃。

    它不是可反查的元素（内容 = 原图本身），却常以更高 conf 出现，
    在合并阶段干扰真元素框 —— 最终"唯一有像素的元素是原图缩略"，检索空转。
    """
    import core.models.http_vision as hv
    from core.models.http_vision import HttpGroundingDINO

    payload = {"image_size": [1400, 1000], "detections": [
        {"bbox_xyxy": [5.7, 9.0, 1392.9, 991.6], "score": 0.557, "phrase": "background scene"},
        {"bbox_xyxy": [926.2, 116.5, 1248.9, 278.5], "score": 0.6052, "phrase": "brand logo"},
    ]}
    monkeypatch.setattr(hv, "_post", lambda *a, **k: payload)
    monkeypatch.setattr(hv, "_read_bytes", lambda ref: b"x")

    boxes = HttpGroundingDINO("http://x").detect("/tmp/a.png", ["logo"], 1400, 1000)
    assert len(boxes) == 1, "整图背景框应被丢弃"
    assert boxes[0]["category"] == "标识"


def test_small_background_box_is_kept(monkeypatch):
    """小面积背景块（非整图）仍是合法元素，不能一刀切丢掉。"""
    import core.models.http_vision as hv
    from core.models.http_vision import HttpGroundingDINO

    payload = {"image_size": [1400, 1000], "detections": [
        {"bbox_xyxy": [0, 0, 400, 200], "score": 0.40, "phrase": "background texture"},
    ]}
    monkeypatch.setattr(hv, "_post", lambda *a, **k: payload)
    monkeypatch.setattr(hv, "_read_bytes", lambda ref: b"x")
    boxes = HttpGroundingDINO("http://x").detect("/tmp/a.png", ["logo"], 1400, 1000)
    assert len(boxes) == 1 and boxes[0]["category"] == "背景图"


def test_default_prompts_do_not_ask_for_full_frame_background():
    """闭集 prompt 不含 `background scene`（从源头避免整图框抢主目标）。"""
    from app.decompose.service import DEFAULT_PROMPTS, _prompts_from_exif

    joined = " ".join(DEFAULT_PROMPTS).lower()
    assert "background" not in joined
    # 有品牌线索时品牌名必须**嵌进短语本体**，而不是只挂在末尾
    ps = _prompts_from_exif({"stock_brand": "nike"})
    assert ps[0] == "nike logo", ps
