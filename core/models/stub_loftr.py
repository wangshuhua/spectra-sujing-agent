"""EfficientLoFTR —— 局部特征几何校验（伪代码替代，**精度与举证**）。

真实实现：`kornia.loftr` + indoor/outdoor 预训练权重；
备选 SuperPoint+SuperGlue（更准更慢）、DISK+LightGlue、Classic(AKAZE+RANSAC) 兜底。
直接对应题面点名的**局部特征匹配**加分项，产出"特征点匹配对数"（如 61 对）作为证据链最硬一环。

伪代码语义：几何一致率由两图指纹的**共有前缀长度**决定（同源→高内点率），
匹配对数按重叠面积线性缩放，且随 crop_ratio 递减 —— 与真实行为方向一致。
"""
from __future__ import annotations

import logging
from typing import Dict

from config import MODELS_STUB
from core.models.base import fingerprint

logger = logging.getLogger(__name__)


class StubEfficientLoFTR:
    name = "efficient_loftr(stub)"

    def __init__(self, weights: str = "outdoor", num_keypoints: int = 2048):
        self.weights = weights
        self.num_keypoints = num_keypoints
        if not MODELS_STUB:
            logger.warning("MODELS_STUB=false 但仍在用 StubEfficientLoFTR —— 请接入真实权重")

    def match(self, path_a: str, path_b: str, crop_ratio_a: float = 1.0, crop_ratio_b: float = 1.0) -> Dict[str, object]:
        fa, fb = fingerprint("loftr", path_a), fingerprint("loftr", path_b)
        shared = 0
        for ca, cb in zip(fa, fb):
            if ca == cb:
                shared += 1
            else:
                break
        # 共有前缀 0~32 → 一致率 0~0.97（同源不同批次通常共享 4~8 位）
        base = min(0.97, shared / 32.0 * 4.0)
        overlap = max(0.0, min(crop_ratio_a, crop_ratio_b))
        inlier = round(min(0.98, base * (0.55 + 0.45 * overlap)), 4)
        matches = int(self.num_keypoints * inlier * 0.05 * (0.4 + 0.6 * overlap))
        return {
            "inlier_ratio": inlier,
            "matches": matches,
            "keypoints_a": self.num_keypoints,
            "keypoints_b": self.num_keypoints,
            "matcher": self.name,
            "backend": "stub",
        }
