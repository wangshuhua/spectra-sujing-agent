"""bge-m3 —— 文本 embedding 1024d（伪代码替代；证据文本/合规说明/授权条款检索）。

选型理由（§3.3）：1024 维 · 8K 上下文 · **稀疏+稠密一套模型两用**，
天然支撑"BM25+向量"混合检索而不必双模型；对照基线 bge-large-zh-v1.5。
不选 Qwen3-Embedding-8B 的原因：4096 维超 pgvector 上限（R8）+ 推理成本高 + 索引体积 4×。

真实实现：网关 `/v1/embeddings`（model=bge-m3）或本地 FlagEmbedding。
"""
from __future__ import annotations

import logging
from typing import Dict, List

from config import EMBED_DIM, MODELS_STUB
from core.models.base import fingerprint, pseudo_vector

logger = logging.getLogger(__name__)


class StubBgeM3:
    name = "bge-m3(stub)"
    dim = EMBED_DIM

    def __init__(self) -> None:
        if not MODELS_STUB:
            logger.warning("MODELS_STUB=false 但仍在用 StubBgeM3 —— 请接网关 /v1/embeddings 或本地 FlagEmbedding")

    def embed_text(self, text: str) -> List[float]:
        return pseudo_vector(fingerprint("bge", (text or "")[:512]), self.dim)

    def embed(self, texts: List[str]) -> List[List[float]]:
        return [self.embed_text(t) for t in texts]

    def embed_sparse(self, text: str) -> Dict[int, float]:
        """稀疏侧输出（bge-m3 的"一套模型两用"能力，喂词账）。

        伪代码：按字/词哈希当 term id，值取 1.0；真实实现返回模型 learned sparse weights。
        """
        out: Dict[int, float] = {}
        fp = fingerprint("sparse", text or "")
        for i in range(0, 16, 2):
            out[int(fp[i:i + 2], 16) * 257 % 65536] = 1.0
        return out
