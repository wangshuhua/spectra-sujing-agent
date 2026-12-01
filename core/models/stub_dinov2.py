"""DINOv2 ViT-L/14 reg —— 全局表征 1024d（伪代码替代，**召回主力**）。

真实实现：`torch.hub.load('facebookresearch/dinov2','dinov2_vitl14_reg')` → CLS+reg token 池化 1024d。
职责：抗裁剪 / 抗调色 / 抗局部遮挡 —— 这是"整图 0 命中、拆开能命中"的物质基础（§3.2）。

伪代码语义：`pseudo_vector(元素内容指纹)`。指纹由 (rgba 产物 digest) 构成，
**公共前缀越长 → 向量夹角越小**（构造性单调，见 base.pseudo_vector），
因此"同一张图同一区域"的跨批次重复入库在冒烟测试里能真的排到前面。
⚠ 这是**同源**信号不是**语义**信号：指纹格式为 `模型名|path|bbox|…`，
共享前缀意味着同一文件/同一区域，而不是同一品牌。语义相似度的真值口径见
UC-07/UC-08（真双塔），别拿伪向量相似度去判侵权等级。
"""
from __future__ import annotations

import logging
from typing import Dict, List, Tuple

from config import MODELS_STUB, VECTOR_DIM
from core.models.base import fingerprint, pseudo_vector

logger = logging.getLogger(__name__)


class StubDINOv2:
    name = "dinov2_vitl14_reg(stub)"
    dim = VECTOR_DIM

    def __init__(self) -> None:
        if not MODELS_STUB:
            logger.warning("MODELS_STUB=false 但仍在用 StubDINOv2 —— 请接入真实权重")
        logger.info("[stub-dinov2] dim=%d metric=COSINE（伪代码，未加载权重）", self.dim)

    def embed_image(self, image_path: str, bbox: Tuple[float, float, float, float] | None = None) -> List[float]:
        key = fingerprint("dino", image_path, *[round(v, 1) for v in (bbox or ())])
        return pseudo_vector(key, self.dim)

    def embed_text(self, text: str) -> List[float]:
        # DINOv2 无文本塔：仅为统一协议提供占位，实际不应被调用
        raise NotImplementedError("DINOv2 没有文本塔；文本侧请用 chinese_clip 或 bge-m3。")

    def embed_batch(self, items: List[Dict[str, object]]) -> List[List[float]]:
        return [self.embed_image(str(i["image_path"]), i.get("bbox")) for i in items]
