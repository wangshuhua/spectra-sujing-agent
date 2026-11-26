"""多模态模型适配层。

本轮（用户要求）**不下载任何权重**，全部为伪代码 stub：
  stub_grounding_dino / stub_sam2 / stub_ocr / stub_people
  stub_dinov2 / stub_chinese_clip / stub_bge_m3 / stub_loftr
接真实权重的步骤见本目录 README.md。
"""
from core.models.registry import (  # noqa: F401
    all_models,
    assert_dim_contract,
    get_body,
    get_detector,
    get_embedder_clip,
    get_embedder_dino,
    get_embedder_text,
    get_matcher,
    get_ocr,
    get_segmenter,
    registry_snapshot,
)
