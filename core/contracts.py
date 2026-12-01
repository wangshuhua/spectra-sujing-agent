"""层间契约：只有两类对象 —— `ElementLayer` 与 `Evidence`（技术方案 §8）。

好处（§8 原文）：任一层可单独评测、单独替换、或整层降级为纯人工流程——换模型不动上下游。
本文件是全工程的**唯一跨层数据结构来源**，api/schemas.py 只做 HTTP 层再导出。
"""
from __future__ import annotations

from typing import Any, ClassVar, Dict, List, Literal, Optional, Tuple

from pydantic import BaseModel, Field

from config import ELEMENT_CATEGORIES, VECTOR_DIM

Category = Literal["背景图", "人物", "商品", "标识", "水印文字"]
SourcePath = Literal["text", "ocr", "body", "logo"]
DomainType = Literal["copyright_stock", "social", "news", "other"]
# Literal 不能在运行时取成员（3.12 也拿不到干净接口），所以枚举白名单单独声明，
# Literal 由测试 test_domain_type_fallback 钉住与它一致。
DOMAIN_TYPES: Tuple[str, ...] = ("copyright_stock", "social", "news", "other")
RiskLevel = Literal["high", "mid", "low", "manual"]


class BBox(BaseModel):
    x: float = 0.0
    y: float = 0.0
    w: float = 0.0
    h: float = 0.0

    @property
    def area(self) -> float:
        return max(0.0, self.w) * max(0.0, self.h)

    def iou(self, other: "BBox") -> float:
        ix = max(self.x, other.x)
        iy = max(self.y, other.y)
        ax = min(self.x + self.w, other.x + other.w)
        ay = min(self.y + self.h, other.y + other.h)
        inter = max(0.0, ax - ix) * max(0.0, ay - iy)
        union = self.area + other.area - inter
        return inter / union if union > 0 else 0.0


class ElementLayer(BaseModel):
    """L2 分解产物：像素级几何 + 引用（**不含像素字节**）。

    `object_key` → MinIO，`vector_ref` → Milvus，三者靠 element_id 串起来（§5.5）。
    """

    element_id: str
    asset_id: str
    batch_id: str = ""
    category: Category = "背景图"
    bbox: BBox = Field(default_factory=BBox)
    crop_ratio: float = 0.0
    source_path: SourcePath = "text"          # 该元素由哪条证据路提出（DINO/OCR/人体/logo）
    conf: float = 0.0
    # 像素引用（MinIO）
    mask_key: str = ""
    rgba_key: str = ""
    # 向量引用（Milvus）
    vector_ref: Dict[str, str] = Field(default_factory=dict)   # {"sj_dino_element": element_id, ...}
    dino_fingerprint: str = ""
    clip_fingerprint: str = ""
    # 业务属性（同时作为 Milvus 标量过滤字段）
    brand: str = ""
    source_domain: str = ""
    is_copyright_stock: bool = False
    license_status: str = "unknown"
    # 语义层（VLM/LLM 产出，可裁剪；不在关键路径）
    description: str = ""
    ocr_text: str = ""
    watermark_no: str = ""
    # 人工修正
    is_manual_fixed: bool = False
    reviewer: str = ""
    extra: Dict[str, Any] = Field(default_factory=dict)

    @classmethod
    def categories(cls) -> List[str]:
        return list(ELEMENT_CATEGORIES)


class Evidence(BaseModel):
    """证据链（§4.7.3 的 15 字段结构；每列可落 CSV 某一列）。"""

    evidence_id: str
    element_id: str
    source_url: str = ""
    domain: str = ""
    domain_type: DomainType = "other"
    sim_global: float = 0.0            # 检索相似度（RRF 融合后归一）
    geo_inlier_ratio: float = 0.0      # LoFTR 几何一致率
    feat_matches: int = 0              # 特征点匹配对数（题面点名的局部特征举证）
    watermark_hit: str = ""
    exif_hit: str = ""
    final_score: float = 0.0           # = sim × geo + 元数据加分 + 水印加分
    risk_level: RiskLevel = "low"
    rationale: str = ""
    trace: Dict[str, Any] = Field(default_factory=dict)
    candidate_thumbnail_key: str = ""  # 命中候选缩略图（MinIO），UI 显示"真查了"
    candidate_brand: str = ""          # 命中候选的品牌（"这一条比中了谁家的图"）

    # ClassVar：类级常量，不是 pydantic 字段（否则每个 Evidence 都背一份列名）
    CSV_COLUMNS: ClassVar[List[str]] = [
        "evidence_id", "element_id", "source_url", "domain", "domain_type",
        "sim_global", "geo_inlier_ratio", "feat_matches", "watermark_hit",
        "exif_hit", "final_score", "risk_level", "rationale",
        "candidate_thumbnail_key", "candidate_brand", "trace",
    ]


class GeoCheck(BaseModel):
    """EfficientLoFTR 几何校验输出。"""

    inlier_ratio: float = 0.0
    matches: int = 0
    backend: str = "stub"


class RecallHit(BaseModel):
    """单路召回命中。"""

    element_id: str
    collection: str
    score: float = 0.0
    rank: int = 0
    meta: Dict[str, Any] = Field(default_factory=dict)


class RetrievalResult(BaseModel):
    """一个元素的完整检索结论（含灰色带标记）。"""

    element_id: str
    hits: List[Evidence] = Field(default_factory=list)
    compare_count: int = 0            # UI 如实显示比对次数（§6：5 元素 × 4 库 = 20）
    in_gray_band: bool = False
    agent_used: bool = False
    agent_engine: str = ""
    escalated_to_human: bool = False
    # 检索过程自述（诚实面板用）：
    #   self_hit        —— 自己的向量在库里查到了自己（入库自检，不算侵权证据）
    #   candidates_compared —— 真正进入比对/出证据的外部候选数
    #   recall_total    —— 双路召回去重后的候选池规模
    extra: Dict[str, Any] = Field(default_factory=dict)


class BatchSummary(BaseModel):
    batch_id: str
    asset_total: int = 0
    element_total: int = 0
    evidence_total: int = 0
    # 诚实计数：分解出的元素里有多少**没能进向量库**（因此不参与检索、不可能有证据）。
    # 没有这两个字段，"27 元素 / 0 证据"就只能靠翻日志归因，
    # 而对外看起来像是"检索召回差"。
    skipped_no_pixels: int = 0
    skipped_embed_failed: int = 0
    embedded_total: int = 0
    risk_counts: Dict[str, int] = Field(default_factory=dict)
    manual_count: int = 0
    elapsed_seconds: float = 0.0
    mock_mode: Dict[str, bool] = Field(default_factory=dict)


# 五类元素闭集（供校验用；来源仍是 config.ELEMENT_CATEGORIES，避免两处各写一份）
ELEMENT_CATEGORIES_CLOSED: ClassVar[List[str]] = list(ELEMENT_CATEGORIES)

# 措辞纪律（R2）：任何给法务读的判定文本必须包含这句话，冒烟脚本按此断言
EVIDENCE_DISCLAIMER: ClassVar[str] = "不构成法律意见"


class AgentDecision(BaseModel):
    """Agent 一次决策（灰色带换查法）。"""

    element_id: str
    round: int = 1
    tool: str = ""
    tool_input: Dict[str, Any] = Field(default_factory=dict)
    observation: Dict[str, Any] = Field(default_factory=dict)
    judgement: str = ""
    stop: bool = False
    cost_ms: int = 0


VectorDim = VECTOR_DIM
