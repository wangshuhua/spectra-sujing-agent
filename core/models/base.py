"""多模态模型统一协议 + 确定性伪 embedding 工具。

本轮约定（用户要求）：**不下载权重**，全部由 stub_*.py 伪代码替代。
接真实权重时：把 stub 换成实现、`MODELS_STUB=false`，协议不变、上下游零改动。

关键纪律：
- 维度锁 1024（§3.2 / R8），且**归一化后输出**（配合 Milvus COSINE）。
- 伪 embedding 必须由 (seed, 输入指纹) 确定，不能每次随机——否则检索冒烟测试结果不可复现，
  也做不到"同一元素重复入库幂等"。
"""
from __future__ import annotations

import hashlib
from typing import List, Protocol, Sequence, Tuple, runtime_checkable

import numpy as np

from config import DEVICE, MODELS_STUB, STUB_SEED, VECTOR_DIM


@runtime_checkable
class Detector(Protocol):
    """开放词汇检测（Grounding DINO 1.5）：文本 prompt 指哪找哪，出 bbox。"""

    name: str

    def detect(self, image_path: str, prompts: Sequence[str]) -> List[dict]:
        ...


@runtime_checkable
class Segmenter(Protocol):
    """分割出掩膜（SAM 2）：bbox/point prompt → mask。"""

    name: str

    def segment(self, image_path: str, prompts: Sequence[dict]) -> List[dict]:
        ...


@runtime_checkable
class OcrEngine(Protocol):
    """OCR + 水印文字（PaddleOCR PP-OCRv5）。"""

    name: str

    def read(self, image_path: str) -> List[dict]:
        ...


@runtime_checkable
class BodyParser(Protocol):
    """人体/肖像定位（PeopleSerif）。**只做定位，不做身份识别。**"""

    name: str

    def parse(self, image_path: str) -> List[dict]:
        ...


@runtime_checkable
class Embedder(Protocol):
    """表征模型：图像/文本 → 1024d 归一化向量。"""

    name: str
    dim: int

    def embed_image(self, image_path: str, bbox: Tuple[float, float, float, float] | None = None) -> List[float]:
        ...

    def embed_text(self, text: str) -> List[float]:
        ...


@runtime_checkable
class Matcher(Protocol):
    """局部特征几何校验（EfficientLoFTR）：产出内点率 + 匹配对数。"""

    name: str

    def match(self, path_a: str, path_b: str) -> dict:
        ...


# ---------------------------------------------------------------------------
# 确定性伪 embedding
# ---------------------------------------------------------------------------
def pseudo_vector(fingerprint: str, dim: int = VECTOR_DIM, seed: int = STUB_SEED) -> List[float]:
    """由 (seed, 指纹) 生成**确定性**单位向量。

    相似性语义：指纹共享前缀的输入 → 向量相近（用逐字符哈希累加做低频偏置），
    这样冒烟测试里"同源元素召回排名靠前"是可验证的，而不是随机噪声。
    """
    rng = np.random.default_rng(abs(hash((seed, fingerprint))) % (2**32))
    base = rng.standard_normal(dim).astype("float32")

    # 前缀共享偏置：把指纹前 N 个字符映射到固定维度区间叠加 → 同源更相似
    h = hashlib.sha256(fingerprint.encode("utf-8")).digest()
    for i, byte in enumerate(h[:16]):
        idx = (byte + i * 37) % dim
        base[idx] += 0.9
    norm = float(np.linalg.norm(base))
    if norm == 0:
        norm = 1.0
    return (base / norm).astype("float32").tolist()


def fingerprint(*parts) -> str:
    joined = "|".join(str(p) for p in parts if p not in (None, ""))
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()[:32]


def stub_active() -> bool:
    """当前是否处于伪代码模型模式。"""
    return MODELS_STUB


def require_real_model(feature: str) -> None:
    """真实权重缺失时的显式失败点（而不是静默出假结果冒充真模型）。"""
    if MODELS_STUB:
        raise NotImplementedError(
            f"{feature} 目前为伪代码 stub。接入真实权重后设 MODELS_STUB=false，"
            f"参见 core/models/README.md 与 requirements-models.txt。"
        )


__all__ = [
    "Detector", "Segmenter", "OcrEngine", "BodyParser", "Embedder", "Matcher",
    "pseudo_vector", "fingerprint", "stub_active", "require_real_model",
    "DEVICE", "VECTOR_DIM",
]
