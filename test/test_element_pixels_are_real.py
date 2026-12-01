"""元素子图必须含**原图真实像素** —— 回归测试。

缺陷（153 真双塔上首次暴露）：
  StubSAM2.render_rgba_png 把 RGB 涂成固定 base_color 的纯色椭圆，
  元素子图里一个原图像素都没有。embed 双塔换成真模型之后：
    · 不同元素的向量彼此 cos ≈ 1.0（纯色 → 同一编码）
    · 真实品牌参照（ref_brands:*，26k~190k 个不同颜色）一条都进不了 top-K
  现象被记成"检索召回不了/模型不行"，实际是**喂进去的图是假的**。

几何近似（stub 椭圆 ≠ 真 mask）是可接受的降级；像素内容作假不可接受。
"""
from __future__ import annotations

from pathlib import Path

from PIL import Image

from core.models.stub_sam2 import StubSAM2


def _gradient_source(tmp: Path) -> str:
    """造一张"每个像素都不一样"的原图，保证退化底色一眼可辨。"""
    src = tmp / "poster.png"
    w = h = 200
    im = Image.new("RGB", (w, h))
    im.putdata([((x * 3) % 256, (y * 5) % 256, (x + y) % 256)
                for y in range(h) for x in range(w)])
    im.save(src)
    return str(src)


def _item(x, y, w, h):
    return {"bbox": {"x": x, "y": y, "w": w, "h": h},
            "mask_rle": {"feather_px": 2}, "category": "标识", "conf": 0.9}


def _uniq_rgb(path: str) -> tuple:
    im = Image.open(path).convert("RGBA")
    px = [(r, g, b) for r, g, b, a in im.getdata() if a > 8]
    return im.size, len(set(px)), len(px)


def test_rgba_carries_real_pixels(tmp_path: Path):
    src = _gradient_source(tmp_path)
    out = str(tmp_path / "e_rgba.png")
    StubSAM2().render_rgba_png(_item(20, 30, 120, 80), out, source_path=src)

    (w, h), uniq, opaque = _uniq_rgb(out)
    assert (w, h) == (120, 80), "子图尺寸应等于 bbox 裁切尺寸"
    assert opaque > 0
    # 纯色退化时 uniq == 1；真实像素裁切后应有成百上千种颜色
    assert uniq > 500, f"元素子图像素疑似纯色退化（唯一颜色数={uniq}）"


def test_rgba_alpha_follows_mask(tmp_path: Path):
    """mask 外必须透明 —— 元素图层的语义是"抠出来的这一块"。"""
    src = _gradient_source(tmp_path)
    out = str(tmp_path / "e_rgba.png")
    StubSAM2().render_rgba_png(_item(10, 10, 100, 100), out, source_path=src)
    im = Image.open(out).convert("RGBA")
    alphas = {p[3] for p in im.getdata()}
    assert 0 in alphas and 255 in alphas


def test_degrades_without_source_but_warns(tmp_path: Path, caplog):
    """原图不可达：分解链不中断，但必须留下 warning（不许静默出假像素）。"""
    out = str(tmp_path / "e_rgba.png")
    with caplog.at_level("WARNING"):
        StubSAM2().render_rgba_png(_item(0, 0, 60, 40), out, source_path="")
    _, uniq, _ = _uniq_rgb(out)
    assert uniq == 1, "无原图时确实退化为纯色（这是已知的降级形态）"
    assert "纯色退化" in caplog.text


def test_bbox_clamped_to_image(tmp_path: Path):
    """bbox 越出原图：按**真实交集**裁（不编造图外像素），且子图仍是真实像素。"""
    src = _gradient_source(tmp_path)
    out = str(tmp_path / "e_rgba.png")
    bbox = {"x": 190, "y": 10, "w": 200, "h": 60}      # 200x200 的图只有右边 10px 可用
    StubSAM2().render_rgba_png({"bbox": bbox, "mask_rle": {"feather_px": 1}},
                               out, source_path=src)
    (w, h), uniq, opaque = _uniq_rgb(out)
    assert (w, h) == (10, 60), "越界部分应被裁掉，而不是补出图外像素"
    assert uniq > 20


def test_bbox_fully_outside_degrades(tmp_path: Path):
    """bbox 完全在图外：退回纯色尺寸正确的产物（不崩、不产 0 字节文件）。"""
    src = _gradient_source(tmp_path)
    out = str(tmp_path / "e_rgba.png")
    bbox = {"x": 900, "y": 900, "w": 40, "h": 30}
    StubSAM2().render_rgba_png({"bbox": bbox, "mask_rle": {"feather_px": 1}},
                               out, source_path=src)
    assert Path(out).stat().st_size > 0
    assert Image.open(out).size == (40, 30)


def test_degenerate_score_check_is_honest():
    """召回分全塌到 1.0 时，检索必须自己喊出来（与像素来源无关的兜底判据）。"""
    from app.retrieval.service import _degenerate_check
    from core.contracts import RecallHit

    flat = [RecallHit(element_id=f"e_{i}", collection="sj_dino", score=1.0, rank=i + 1)
            for i in range(6)]
    assert "塌缩" in _degenerate_check(flat)

    healthy = [RecallHit(element_id=f"e_{i}", collection="sj_dino",
                         score=1.0 - 0.1 * i, rank=i + 1) for i in range(6)]
    assert _degenerate_check(healthy) == ""


def test_duplicate_images_are_not_flagged_as_degenerate():
    """同一张海报重复入库 → 元素子图字节相同 → cos=1.0 是**正确的重复检出**。

    第一版判据用"全 >=0.999"，把这种情形误报成相似度失真，
    等于给可信结果贴了"失真"标签，比不报更糟。
    """
    from app.retrieval.service import _degenerate_check
    from core.contracts import RecallHit

    dup = [RecallHit(element_id=f"e_{i}", collection="sj_dino", score=1.0, rank=i + 1)
           for i in range(3)]
    assert _degenerate_check(dup) == "", "候选数不足或全为同一份像素：不算退化"
