"""模型注册中心：按 config 决定用 stub 还是真实实现（本轮全部 stub）。

业务侧统一 `from core.models.registry import get_detector, get_embedder ...`，
换实现只改这里，上下游不动（§8 层间契约的收益）。
"""
from __future__ import annotations

import logging
from functools import lru_cache
from typing import Any, Dict

from config import MODEL_REGISTRY, MODELS_STUB, VECTOR_DIM
from core.models.stub_chinese_clip import StubChineseCLIP
from core.models.stub_dinov2 import StubDINOv2
from core.models.stub_grounding_dino import StubGroundingDINO
from core.models.stub_loftr import StubEfficientLoFTR
from core.models.stub_ocr import StubPaddleOCR
from core.models.stub_people import StubPeopleSerif
from core.models.stub_sam2 import StubSAM2
from core.models.stub_bge_m3 import StubBgeM3

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def get_detector() -> StubGroundingDINO:
    # 真实分支：if not MODELS_STUB: return RealGroundingDINO(device=DEVICE)
    return StubGroundingDINO()


@lru_cache(maxsize=1)
def get_segmenter() -> StubSAM2:
    return StubSAM2()


@lru_cache(maxsize=1)
def get_ocr() -> StubPaddleOCR:
    return StubPaddleOCR()


@lru_cache(maxsize=1)
def get_body() -> StubPeopleSerif:
    return StubPeopleSerif()


@lru_cache(maxsize=1)
def get_embedder_dino() -> StubDINOv2:
    return StubDINOv2()


@lru_cache(maxsize=1)
def get_embedder_clip() -> StubChineseCLIP:
    return StubChineseCLIP()


@lru_cache(maxsize=1)
def get_embedder_text() -> StubBgeM3:
    return StubBgeM3()


@lru_cache(maxsize=1)
def get_matcher() -> StubEfficientLoFTR:
    return StubEfficientLoFTR()


def all_models() -> Dict[str, Any]:
    return {
        "detector": get_detector(),
        "segmenter": get_segmenter(),
        "ocr": get_ocr(),
        "body": get_body(),
        "embed_dino": get_embedder_dino(),
        "embed_clip": get_embedder_clip(),
        "embed_text": get_embedder_text(),
        "matcher": get_matcher(),
    }


def registry_snapshot() -> list:
    """给 model_ver 表用（幂等 upsert）。"""
    rows = []
    for key, meta in MODEL_REGISTRY.items():
        row = dict(meta)
        row["registry_key"] = key
        row["is_stub"] = bool(MODELS_STUB)
        rows.append(row)
    return rows


def assert_dim_contract() -> None:
    """启动自检：视觉/文本表征维度必须锁 1024（R8）。"""
    for name in ("embed_dino", "embed_clip", "embed_text"):
        dim = getattr(all_models()[name], "dim", None)
        if dim != VECTOR_DIM:
            raise RuntimeError(
                f"{name} 维度 {dim} != 约定 {VECTOR_DIM}。维度混用会导致向量索引整体重建（R8），"
                f"且 4096 维超 pgvector 2000 维上限。"
            )
    logger.info("表征维度自检通过：%d 维（COSINE）", VECTOR_DIM)
