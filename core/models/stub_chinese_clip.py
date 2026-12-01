"""Chinese-CLIP ViT-H-14 —— 跨模态表征 1024d（伪代码替代，**召回补集**）。

真实实现：`open_clip.create_model_and_transforms('ViT-H-14', pretrained='laion2b_s32b_b79k')`
（或 MUGE Chinese-CLIP 权重），文本/图像同空间、L2 归一化后点积即 COSINE 相似度。
职责：中文 query→图、仿冒字标、矢量重绘 —— 补 DINOv2 抓不住的"字标近似"（§3.2）。

伪代码语义：文本与图像**共享同一指纹空间**（两边都走规范化字符串的伪向量，
规范化串相同 → 向量相同），
使"文字近似描述的 query"能召回对应元素，从而可验证双路召回的互补性。
"""
from __future__ import annotations

import re
import logging
from typing import List, Tuple

from config import MODELS_STUB, VECTOR_DIM
from core.models.base import fingerprint, pseudo_vector

logger = logging.getLogger(__name__)

_STRIP = re.compile(r"[\s，。、,.!！?？:：;；\"'（）()【】\[\]]+")


class StubChineseCLIP:
    name = "chinese_clip_vit_h14(stub)"
    dim = VECTOR_DIM

    def __init__(self) -> None:
        if not MODELS_STUB:
            logger.warning("MODELS_STUB=false 但仍在用 StubChineseCLIP —— 请接入真实权重")
        logger.info("[stub-clip] dim=%d metric=COSINE（伪代码，未加载权重）", self.dim)

    @staticmethod
    def _normalize(text: str) -> str:
        return _STRIP.sub("", (text or "").lower())[:24]

    def embed_text(self, text: str) -> List[float]:
        return pseudo_vector(fingerprint("clip_txt", self._normalize(text)), self.dim)

    def embed_image(self, image_path: str, bbox: Tuple[float, float, float, float] | None = None,
                    caption: str = "") -> List[float]:
        # 伪代码：把元素描述并入图像指纹，模拟"图文同空间"
        key = fingerprint("clip_img", image_path, self._normalize(caption))
        return pseudo_vector(key, self.dim)

    def similarity(self, vec_a: List[float], vec_b: List[float]) -> float:
        import numpy as np

        a, b = np.asarray(vec_a, "float32"), np.asarray(vec_b, "float32")
        return float(a @ b)
