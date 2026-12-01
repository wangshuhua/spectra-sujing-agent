"""送检 bbox 必须落在"送进去那份像素"的坐标系里 —— 回归测试。

缺陷（153 真双塔上首次暴露，且是**静默**失败）：
  L2 落盘的 `{batch}/{element}/rgba.png` 尺寸 = **bbox 裁切后**的 w×h；
  而 `layer.bbox` 是**原图坐标系**。embed/retrieval 直接把原图 bbox 递给
  子图 → 服务裁出图外区域 → HTTP 400「bbox 裁出的区域过小」。
  最坏的不是报错，是**报错的形态**：批次照样 200、日志里
  "分解完成 elements=12"，但 element_total=0、evidence_total=0
  —— 看起来像"模型召回能力差"，实际是坐标口径串了。

因此这里既断言"取满幅"，也断言"取不到像素时不静默返回零框"。
"""
from __future__ import annotations

from pathlib import Path

from config import MINIO_BUCKET_ELEMENTS
from core.contracts import BBox, ElementLayer
from core.storage import minio_gateway
from utils import element_crop_bbox


def _write_crop(key: str, w: int, h: int) -> None:
    from PIL import Image

    store = minio_gateway()
    if store._client is not None:
        return          # 真 MinIO 环境下这条用例不适用（不强行造网络依赖）
    target = store.mock_root / MINIO_BUCKET_ELEMENTS / key
    target.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGBA", (w, h), (200, 30, 40, 255)).save(target)


def test_crop_bbox_uses_crop_dimensions_not_source_image(layer):
    """子图 120×80、原图 bbox (10,20,120,80)：必须回 (0,0,120,80)。

    原图 bbox 直接递进去的错法是 (10,20,...)：在 120 宽的子图上
    x=10 → 右边越界、h 被裁成负数，正是线上 400 的由来。
    """
    _write_crop(layer.rgba_key, 120, 80)
    bbox = element_crop_bbox(layer.rgba_key, (10, 20, 120, 80))
    assert bbox == (0, 0, 120, 80), bbox


def test_tall_crop_does_not_inherit_original_image_height(layer):
    """背景图这类"原图上很扁、子图独立"的元素最容易暴露口径错误。"""
    key = "regress/bgtall/rgba.png"
    _write_crop(key, 1600, 738)
    # 原图坐标：y=0,h=738 合法；但子图高 738，若沿用 y=100 就裁掉 100 行内容
    bbox = element_crop_bbox(key, (0, 100, 1600, 738))
    assert bbox == (0, 0, 1600, 738), bbox


def test_missing_pixels_falls_back_to_given_bbox(layer):
    """读不到像素时退回调用方给的 bbox，而不是 (0,0,0,0)（零框会被服务判非法）。"""
    bbox = element_crop_bbox("regress/does-not-exist/rgba.png", (7, 8, 300, 200))
    assert bbox == (7, 8, 300, 200), bbox


def test_degenerate_crop_still_falls_back():
    """小于 8×8 的子图（渲染失败的残留）不该被当成"整幅送检"。"""
    key = "regress/tiny/rgba.png"
    _write_crop(key, 4, 4)
    bbox = element_crop_bbox(key, (1, 2, 640, 480))
    assert bbox == (1, 2, 640, 480), bbox


def test_embed_and_retrieval_share_one_helper():
    """两处必须用同一个函数：入库裁法与查询裁法不一致时相似度会莫名偏低。"""
    import app.embed.service as embed_mod
    import app.retrieval.service as ret_mod

    assert embed_mod.element_crop_bbox is ret_mod.element_crop_bbox is element_crop_bbox
