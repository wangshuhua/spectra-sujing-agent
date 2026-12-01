"""SAM 2 (hiera-base-plus) —— 分割出掩膜（伪代码替代，不下载权重）。

真实实现要点：
    from sam2.build_sam import build_sam2
    predictor = Sam2ImagePredictor(build_sam2(CONFIG, CKPT, device=DEVICE))
    predictor.set_image(image_bgr)
    masks, scores, _ = predictor.predict(box=np.array([x1, y1, x2, y2]))
CPU 兜底路线（R9）：MobileSAM / FastSAM；边界质量优先：SAM-HQ。

伪代码语义：按 bbox 生成**羽化椭圆 mask**（0/1 + 边界过渡带），
并合成 RGBA（RGB = 原图真实像素裁切、A = mask）→ 下游"元素图层"有真实可用的 png 产物，
且**含真实像素内容**（否则真双塔下向量会全部塌缩，见 render_rgba_png）。
"""
from __future__ import annotations

import logging
from typing import Dict, List

from config import MODELS_STUB
from core.models.base import fingerprint

logger = logging.getLogger(__name__)


class StubSAM2:
    name = "sam2_hiera_base_plus(stub)"

    def __init__(self, points_per_side: int = 32):
        self.points_per_side = points_per_side
        if not MODELS_STUB:
            logger.warning("MODELS_STUB=false 但仍在用 StubSAM2 —— 请接入真实权重")

    def segment(self, image_path: str, prompts: List[dict], width: int = 1200, height: int = 800) -> List[dict]:
        """prompts: detect() 的输出；返回附加 mask 概率图（RLE 压缩描述）的元素。"""
        results: List[dict] = []
        for item in prompts:
            bbox = item["bbox"]
            fp = fingerprint("sam2", image_path, bbox["x"], bbox["y"], bbox["w"], bbox["h"])
            feather = max(1, int(min(bbox["w"], bbox["h"]) * 0.04))
            results.append({
                **item,
                "mask_rle": {
                    "shape": [round(bbox["h"]), round(bbox["w"])],
                    "kind": "feathered_ellipse",
                    "feather_px": feather,
                    "digest": fp,
                },
                "mask_conf": round(min(0.99, item["conf"] + 0.05), 4),
                "segmenter": self.name,
            })
        logger.debug("[stub-sam2] %s ← %d masks", image_path, len(results))
        return results

    def render_mask_png(self, item: dict, out_path: str) -> str:
        """把伪 mask 真的画成 PNG（下游/前端有可视产物，不只是 JSON）。"""
        from PIL import Image, ImageDraw

        w = max(1, int(item["bbox"]["w"]))
        h = max(1, int(item["bbox"]["h"]))
        img = Image.new("L", (w, h), 0)
        draw = ImageDraw.Draw(img)
        pad = item["mask_rle"]["feather_px"]
        draw.ellipse([pad, pad, w - pad, h - pad], fill=255)
        img.save(out_path)
        return out_path

    def render_rgba_png(self, item: dict, out_path: str, base_color=(180, 180, 190),
                        source_path: str = "") -> str:
        """伪 RGBA 图层 = **原图真实像素** × 椭圆 alpha。

        ★ 为什么必须带 source_path（曾经的红线）：
          旧实现把 RGB 涂成固定 base_color 的纯色椭圆，元素子图不含任何原图信息。
          embed 双塔换成真模型后，所有纯色子图 cos≈1.0 → 检索侧表现为
          "不同元素的向量彼此全等、真实品牌参照一条都召不回"。
          几何近似（椭圆 vs 真 mask）可以接受，像素内容不能是假的。

        source_path 缺失/读不到时退回纯色（分解链不中断），并打 warning：
        这条元素的向量不可用于相似度判同。
        """
        from PIL import Image, ImageDraw

        bbox = item["bbox"]
        w = max(1, int(bbox["w"]))
        h = max(1, int(bbox["h"]))

        rgb = None
        if source_path:
            try:
                with Image.open(source_path) as src:
                    src = src.convert("RGB")
                    x1 = max(0, int(round(float(bbox["x"]))))
                    y1 = max(0, int(round(float(bbox["y"]))))
                    x2 = min(src.width, x1 + w)
                    y2 = min(src.height, y1 + h)
                    if x2 - x1 >= 8 and y2 - y1 >= 8:
                        rgb = src.crop((x1, y1, x2, y2))
                        w, h = rgb.size
            except Exception as exc:      # noqa: BLE001  原图不可读不阻塞分解
                logger.warning("[stub-sam2] 原图裁切失败 %s bbox=%s：%s",
                               source_path, bbox, exc)
                rgb = None
        if rgb is None:
            logger.warning("[stub-sam2] 元素无原图底色可用（纯色退化，向量不可判同）bbox=%s",
                           bbox)

        alpha = Image.new("L", (w, h), 0)
        pad = item["mask_rle"]["feather_px"]
        ImageDraw.Draw(alpha).ellipse([pad, pad, w - pad, h - pad], fill=255)

        if rgb is None:
            rgba = Image.new("RGBA", (w, h), base_color + (0,))
            rgba.putalpha(alpha)
        else:
            rgba = rgb.convert("RGBA")
            rgba.putalpha(alpha)
        rgba.save(out_path)
        return out_path
