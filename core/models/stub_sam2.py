"""SAM 2 (hiera-base-plus) —— 分割出掩膜（伪代码替代，不下载权重）。

真实实现要点：
    from sam2.build_sam import build_sam2
    predictor = Sam2ImagePredictor(build_sam2(CONFIG, CKPT, device=DEVICE))
    predictor.set_image(image_bgr)
    masks, scores, _ = predictor.predict(box=np.array([x1, y1, x2, y2]))
CPU 兜底路线（R9）：MobileSAM / FastSAM；边界质量优先：SAM-HQ。

伪代码语义：按 bbox 生成**羽化椭圆 mask**（0/1 + 边界过渡带），
并合成 RGBA（RGB 取原图均值近似、A = mask）→ 下游"元素图层"有真实可用的 png 产物。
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

    def render_rgba_png(self, item: dict, out_path: str, base_color=(180, 180, 190)) -> str:
        """伪 RGBA 图层：椭圆不透明、外部透明。真实实现为原图 RGB × mask alpha。"""
        from PIL import Image, ImageDraw

        w = max(1, int(item["bbox"]["w"]))
        h = max(1, int(item["bbox"]["h"]))
        rgba = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        draw = ImageDraw.Draw(rgba)
        pad = item["mask_rle"]["feather_px"]
        r, g, b = base_color
        draw.ellipse([pad, pad, w - pad, h - pad], fill=(r, g, b, 255))
        rgba.save(out_path)
        return out_path
