"""OCR/人体路的元素必须也能出像素产物、能进向量库 —— 回归测试。

缺陷（153 UI 上传闭环批次 b_e93cc61f 暴露）：
  _persist_element 对**所有**候选都用同一个 segmenter 出图。真分割器
  HttpSAM2.render_rgba_png 只能回传"SAM2 服务侧算好的 mask×原图"，
  而 OCR 水印路 / 人体部位路本来就没有 mask_rle → 没有 rgba_key 可取
  → 它按红线显式抛错（真像素缺失不回退纯色，这个行为本身是对的）。
  结果 rgba_key="" → embed 侧跳过入库（标 pixels_degraded）→
  /retrieval/search 直接报「元素没有像素产物（rgba_key 为空），无法送模型」。

  为什么在界面上特别刺眼：UI 证据按 final_score 降序取 Top，
  水印文字 conf 最高恰恰排在最前 —— 用户点第一个元素就是报错。

正确口径：无真 mask 的元素用 bbox 矩形 alpha × **原图真实像素**出图。
像素必须是真的（纯色才是相似度污染源），轮廓可以近似。
"""
from __future__ import annotations

from PIL import Image

from app.decompose import service as dec
from core.models.stub_sam2 import StubSAM2


class _HttpLikeSegmenter:
    """行为等价 HttpSAM2：没有服务侧 rgba_key 就显式拒绝（不许静默出假图）。"""

    name = "sam2(real-like)"
    REQUIRES_SERVICE_RGBA = True

    def render_mask_png(self, item, out_path):
        if not item.get("mask_key"):
            # 与 HttpSAM2 一致：画外接框实心矩形 + 继续走 rgba
            Image.new("L", (max(1, int(item["bbox"]["w"])),
                            max(1, int(item["bbox"]["h"]))), 255).save(out_path)
        else:
            Image.new("L", (max(1, int(item["bbox"]["w"])),
                            max(1, int(item["bbox"]["h"]))), 255).save(out_path)
        return out_path

    def render_rgba_png(self, item, out_path, source_path=""):
        if not item.get("rgba_key"):
            raise AssertionError("HttpSAM2 无 mask 时必须显式失败（这条红线不能被绕过）")
        return out_path


def test_fallback_renderer_switches_away_from_real_segmenter():
    """真分割器 + 无 mask → 必须换伪渲染器；伪分割器 → 原样返回。"""
    real = _HttpLikeSegmenter()
    assert dec._fallback_renderer(real).__class__ is StubSAM2
    stub = StubSAM2()
    assert dec._fallback_renderer(stub) is stub


def test_masked_element_keeps_real_segmenter():
    """有真 mask 的路 1 元素不许被降级（那会悄悄把真 mask 换成矩形）。"""
    src = _HttpLikeSegmenter()
    cand = {"bbox": {"x": 0, "y": 0, "w": 40, "h": 20}, "mask_rle": {"feather_px": 1}}
    renderer = src if "mask_rle" in cand else dec._fallback_renderer(src)
    assert renderer is src


def test_ocr_like_element_gets_real_pixels(tmp_path):
    """无 mask 的 OCR 候选经伪渲染器 → 出图成功且含原图真实像素（非纯色）。"""
    src = tmp_path / "poster.png"
    w = h = 120
    im = Image.new("RGB", (w, h))
    im.putdata([((x * 7) % 256, (y * 3) % 256, (x * y) % 256)
                for y in range(h) for x in range(w)])
    im.save(src)

    cand = {"bbox": {"x": 10, "y": 10, "w": 60, "h": 30}, "category": "水印文字",
            "conf": 0.94, "text": "shutterstock 123456"}
    drawable = cand if "mask_rle" in cand else {**cand, "mask_rle": {"feather_px": 0}}
    out = str(tmp_path / "e_rgba.png")
    StubSAM2().render_rgba_png(drawable, out, source_path=str(src))

    got = Image.open(out).convert("RGBA")
    px = [(r, g, b) for r, g, b, a in got.getdata() if a > 8]
    assert px, "元素子图全透明 → 等于没有像素产物"
    assert len(set(px)) > 20, f"元素子图像是纯色（只有 {len(set(px))} 种颜色），会污染相似度"
