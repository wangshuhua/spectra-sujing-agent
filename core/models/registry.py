"""模型注册中心：按 config 决定用 stub 还是真实实现（本轮全部 stub）。

业务侧统一 `from core.models.registry import get_detector, get_embedder ...`，
换实现只改这里，上下游不动（§8 层间契约的收益）。
"""
from __future__ import annotations

import logging
from functools import lru_cache
from typing import Any, Dict

from config import (
    EMBED_BASE,
    EMBED_USE_REAL,
    LOFTR_BASE,
    LOFTR_USE_REAL,
    MODEL_REGISTRY,
    MODELS_STUB,
    VECTOR_DIM,
)
from config import _capability_real
from core.models.stub_chinese_clip import StubChineseCLIP
from core.models.stub_dinov2 import StubDINOv2
from core.models.stub_grounding_dino import StubGroundingDINO
from core.models.stub_loftr import StubEfficientLoFTR
from core.models.stub_ocr import StubPaddleOCR
from core.models.stub_people import StubPeopleSerif
from core.models.stub_sam2 import StubSAM2
from core.models.stub_bge_m3 import StubBgeM3

# 真实实现按需导入：没有 requests/网络也不该影响 stub 路径启动
try:  # pragma: no cover - 环境相关
    from core.models.http_embed import make_clip_embedder, make_dino_embedder
    _HTTP_EMBED_IMPORTABLE = True
except Exception as _exc:  # pragma: no cover
    make_clip_embedder = make_dino_embedder = None  # type: ignore[assignment]
    _HTTP_EMBED_IMPORTABLE = False
    logger_import_error = _exc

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
def get_embedder_dino():
    """DINOv2：EMBED_USE_REAL=true 时走 spectra-embed 真服务，否则伪代码。"""
    if EMBED_USE_REAL and _HTTP_EMBED_IMPORTABLE:
        return make_dino_embedder(EMBED_BASE)
    if EMBED_USE_REAL and not _HTTP_EMBED_IMPORTABLE:
        logger.error("EMBED_USE_REAL=true 但 http_embed 不可导入（%s）→ 回落 stub，结果含伪分数",
                     globals().get("logger_import_error"))
    return StubDINOv2()


@lru_cache(maxsize=1)
def get_embedder_clip():
    """Chinese-CLIP：同 DINOv2，图文同空间那一路（中文 query→元素）走真服务。"""
    if EMBED_USE_REAL and _HTTP_EMBED_IMPORTABLE:
        return make_clip_embedder(EMBED_BASE)
    return StubChineseCLIP()


@lru_cache(maxsize=1)
def get_embedder_text() -> StubBgeM3:
    """bge-m3 文本表征。spectra-embed 只提供 CLIP 文本塔，**不能**顶替 bge-m3；
    需要真值请配 TEXT_EMBED_BASE 指向 bge-m3 服务（网关 or 本地推理）。"""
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
        # 逐能力位如实上报：某一路接了真服务就不再算 stub。
        # ★ 只写 is_stub 一个字段：model_ver 表没有 is_real 列，多塞键会在
        #   ModelVer(**row) 处 TypeError（真踩到）。要看哪一路是真值，读 is_stub=false 即可。
        real = _capability_real(key)
        row["is_stub"] = not real
        # 版本串带真/伪后缀：库里读到 embed_dino 的 version 就知道这批向量是谁算的，
        # 换模型时指纹口径变化 → 自动触发重刷（§5.5），不靠人记。
        if real:
            row["version"] = str(row.get("version", "")).replace("-stub", "-real")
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
