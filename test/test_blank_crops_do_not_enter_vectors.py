"""空白子图不许进向量库 —— 回归测试。

缺陷（153 UI 上传闭环暴露）：
  伪 OCR 会以高置信（conf 0.94 / brand=Shutterstock）框出图上**没有内容**的区域。
  修掉"OCR 路元素出不了图"之后，这些空白子图照样能过 rgba_key 非空这道闸，
  进库后被真双塔编成同一类"空白向量"、彼此 cos≈1.0：
    · 检索侧报 vector_degenerate（相似度失真）
    · UI 里它们还因为 conf 最高排在最前面
  比"干脆没有产物"更容易被误当成"查到了满分命中"。

闸门口径：按**有效像素（alpha>8）**的 RGB 标准差判空白 ——
不过滤 alpha 的话，任何 mask 元素都会因透明区被算成"高方差有内容"，闸门形同虚设。
"""
from __future__ import annotations

import numpy as np
from PIL import Image

from app.embed.service import BLANK_STD_THRESHOLD, _blankness_of


def _texture(h: int, w: int):
    """h×w×3 的 uint8 渐变（每个像素都不一样，用来代表"有内容"）。"""
    yy, xx = np.mgrid[0:h, 0:w]
    ch = ((xx * 7) % 256)[..., None] + np.arange(3)[None, None, :] * 31
    return (ch % 256).astype("uint8")


def _write(path, kind: str, size=(40, 30)):
    w, h = size
    arr = np.zeros((h, w, 4), dtype="uint8")
    if kind == "blank":                     # 全透明 → 无有效像素
        pass
    elif kind == "white":                   # 不透明纯白
        arr[..., :3] = 255
        arr[..., 3] = 255
    elif kind == "masked_flat_logo":        # 椭圆内不透明纯白 logo（真产物形态）
        yy, xx = np.mgrid[0:h, 0:w]
        inside = ((xx - w / 2) ** 2 / (w / 2.2) ** 2 + (yy - h / 2) ** 2 / (h / 2.2) ** 2) <= 1
        arr[..., :3] = 255
        arr[..., 3] = np.where(inside, 255, 0)
    elif kind == "real":                    # 不透明真实纹理
        arr[..., :3] = _texture(h, w)
        arr[..., 3] = 255
    Image.fromarray(arr, "RGBA").save(path)
    return str(path)


def test_all_transparent_is_blank(tmp_path):
    assert _blankness_of(_write(tmp_path / "a.png", "blank")) == 0.0


def test_pure_white_is_blank(tmp_path):
    std = _blankness_of(_write(tmp_path / "b.png", "white"))
    assert std <= BLANK_STD_THRESHOLD, "纯白子图必须判为空白"


def test_real_texture_is_not_blank(tmp_path):
    std = _blankness_of(_write(tmp_path / "c.png", "real"))
    assert std > BLANK_STD_THRESHOLD, "有内容的子图不该被误杀"


def test_flat_logo_pixels_are_measured_after_alpha(tmp_path):
    """mask 外的透明区不能把扁平色 logo 抬成"有内容"——必须按有效像素算。

    这条同时钉住两个方向：椭圆内是纯白 → 判空白；
    若实现忘了过滤 alpha，透明像素会把 std 抬到 110+ → 误判为有内容。
    """
    std = _blankness_of(_write(tmp_path / "d.png", "masked_flat_logo"))
    assert std <= BLANK_STD_THRESHOLD, (
        f"扁平纯白 logo 应判空白，实测 std={std} —— 大概率是没按 alpha 过滤有效像素")


def test_unreadable_file_does_not_block(tmp_path):
    """读不出来返回 None（不拦），把失败留给下游显式报错，而不是在这里静默跳过。"""
    assert _blankness_of(str(tmp_path / "not_a_real_file.png")) is None


def test_bbox_crop_is_used_for_full_image_rgba(tmp_path):
    """整图形态的 RGBA：bbox 外是别的品牌内容时，不能替 bbox 内的空白"作证"。"""
    arr = np.zeros((100, 100, 4), dtype="uint8")
    arr[..., :3] = 255
    arr[..., 3] = 255
    arr[0:30, 0:30, :3] = _texture(30, 30)
    p = str(tmp_path / "full.png")
    Image.fromarray(arr, "RGBA").save(p)
    whole = _blankness_of(p)
    crop = _blankness_of(p, (60, 60, 30, 30))       # 右下那块是纯白
    assert whole > BLANK_STD_THRESHOLD, "整图有内容（前提校验）"
    assert crop <= BLANK_STD_THRESHOLD, "bbox 内为空白必须判空白（否则闸门被图外内容糊弄）"


def test_bbox_fully_outside_image_is_blank(tmp_path):
    """bbox 整块在图外 → 元素根本没有像素，判空白（不许退回整图统计"借证"）。

    反例（写这道闸时踩过的口径）：裁不到就 fallback 到"按有效像素统计全图"，
    于是原图别处的真实纹理会替一个空白元素作证，闸门在最需要它的
    整图形态 RGBA 上直接失效。
    """
    p = _write(tmp_path / "e.png", "real")
    assert _blankness_of(p, (900, 900, 50, 50)) == 0.0


def test_threshold_leaves_headroom_for_flat_brand_logos(tmp_path):
    """品牌 logo 常见扁平双色：std 必须落在阈值之上，否则会把真命中误杀。"""
    arr = np.zeros((40, 60, 4), dtype="uint8")
    arr[..., :3] = (10, 10, 10)          # 深色底
    arr[:, 20:40, :3] = (250, 250, 250)  # 浅色标（约占 1/3 面积）
    arr[..., 3] = 255
    p = str(tmp_path / "logo.png")
    Image.fromarray(arr, "RGBA").save(p)
    std = _blankness_of(p)
    # bbox 兜底：SAM2 服务侧回传整图尺寸 RGBA，元素只在 bbox 区域内
    assert _blankness_of(p, (0, 0, arr.shape[1], arr.shape[0])) is not None
    assert std > BLANK_STD_THRESHOLD * 5, (
        f"双色 logo std={std} 距阈值太近（{BLANK_STD_THRESHOLD}），阈值有误杀风险")
