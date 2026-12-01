"""事实账（PostgreSQL）ORM —— 技术方案 §5.4 八张表，逐字段对应。

纪律：
- `evidence` 每一列都必须能落到 CSV 的某一列（"低风险也必须出证据"的 DB 级保证）。
- PG **禁止**放 image bytes，只存 object_key（§5.5）。
- `model_ver` 是换 embedding 模型时做 A/B 与灰度回滚的前提。
- `build_queue` 状态权威在此表，Redis 只当就绪指针。
"""
from __future__ import annotations

from datetime import datetime

from sqlalchemy import (
    JSON,
    Boolean,
    DateTime,
    Float,
    Index,
    Integer,
    String,
    Text,
)
from sqlalchemy.orm import Mapped, mapped_column

from database import Base


class Batch(Base):
    """批次台账（L1）。"""

    __tablename__ = "batch"

    batch_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    name: Mapped[str] = mapped_column(String(256), default="")
    zip_key: Mapped[str] = mapped_column(String(512), default="")   # MinIO object_key
    uploaded_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.now)
    sla_deadline: Mapped[datetime] = mapped_column(DateTime, nullable=True)
    asset_total: Mapped[int] = mapped_column(Integer, default=0)
    state: Mapped[str] = mapped_column(String(32), default="queued")  # queued|running|done|partial
    app_id: Mapped[str] = mapped_column(String(64), default="", index=True)
    module_id: Mapped[str] = mapped_column(String(64), default="")
    update_time: Mapped[datetime] = mapped_column(DateTime, default=datetime.now, onupdate=datetime.now)
    update_by: Mapped[str] = mapped_column(String(64), default="")


class Asset(Base):
    """单张素材。sha256 + model_ver 是全局幂等键。"""

    __tablename__ = "asset"

    asset_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    batch_id: Mapped[str] = mapped_column(String(64), index=True)
    filename: Mapped[str] = mapped_column(String(512), default="")
    sha256: Mapped[str] = mapped_column(String(64), index=True, default="")
    object_key: Mapped[str] = mapped_column(String(512), default="")
    width: Mapped[int] = mapped_column(Integer, default=0)
    height: Mapped[int] = mapped_column(Integer, default=0)
    exif: Mapped[dict] = mapped_column(JSON, default=dict)           # EXIF/stock-id → 词账
    risk_level: Mapped[str] = mapped_column(String(16), default="")  # high|mid|low
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.now)

    __table_args__ = (Index("ix_asset_batch_sha", "batch_id", "sha256", unique=True),)


class Element(Base):
    """L2 分解产出的元素图层（五类闭集）。像素在 MinIO，这里只存引用。"""

    __tablename__ = "element"

    element_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    asset_id: Mapped[str] = mapped_column(String(64), index=True)
    batch_id: Mapped[str] = mapped_column(String(64), index=True, default="")
    category: Mapped[str] = mapped_column(String(32), index=True)     # 背景图|人物|商品|标识|水印文字
    bbox: Mapped[dict] = mapped_column(JSON, default=dict)             # {x,y,w,h}
    mask_key: Mapped[str] = mapped_column(String(512), default="")     # → MinIO
    rgba_key: Mapped[str] = mapped_column(String(512), default="")     # → MinIO
    source_path: Mapped[str] = mapped_column(String(16), default="text")  # text|ocr|body|logo
    conf: Mapped[float] = mapped_column(Float, default=0.0)
    crop_ratio: Mapped[float] = mapped_column(Float, default=0.0)      # Milvus 标量过滤字段
    brand: Mapped[str] = mapped_column(String(128), default="")
    source_domain: Mapped[str] = mapped_column(String(128), default="")
    is_copyright_stock: Mapped[bool] = mapped_column(Boolean, default=False)
    license_status: Mapped[str] = mapped_column(String(32), default="unknown")
    # 特征引用（向量在 Milvus，这里只存指纹，§5.5）
    dino_fingerprint: Mapped[str] = mapped_column(String(64), default="")
    clip_fingerprint: Mapped[str] = mapped_column(String(64), default="")
    is_manual_fixed: Mapped[bool] = mapped_column(Boolean, default=False)
    reviewer: Mapped[str] = mapped_column(String(64), default="")
    fixed_at: Mapped[datetime] = mapped_column(DateTime, nullable=True)
    # 像素产物诚实标记：True = 该元素**没有可用于相似度判同的真实子图**
    # （典型成因：伪 OCR / 伪人体解析造的假框落在空白区，或分割服务判定 mask
    # 面积过低拒绝出图）。这类元素不会进向量库、不参与检索，UI 必须明示，
    # 否则演示时会把"没有结果"看成"没有侵权"。
    pixels_degraded: Mapped[bool] = mapped_column(Boolean, default=False)
    pixels_note: Mapped[str] = mapped_column(String(512), default="")
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.now)

    __table_args__ = (Index("ix_element_asset_cat", "asset_id", "category"),)


class Evidence(Base):
    """证据链（L3 产出）—— 占评分 20% 的物理载体，每列可落 CSV。"""

    __tablename__ = "evidence"

    evidence_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    element_id: Mapped[str] = mapped_column(String(64), index=True)
    source_url: Mapped[str] = mapped_column(String(1024), default="")
    domain: Mapped[str] = mapped_column(String(256), default="")
    domain_type: Mapped[str] = mapped_column(String(32), default="other")  # copyright_stock|social|news|other
    sim_global: Mapped[float] = mapped_column(Float, default=0.0)          # 检索相似度
    geo_inlier_ratio: Mapped[float] = mapped_column(Float, default=0.0)    # 几何一致率
    feat_matches: Mapped[int] = mapped_column(Integer, default=0)          # 特征点匹配对数（举证）
    watermark_hit: Mapped[str] = mapped_column(String(256), default="")    # 水印编号命中
    exif_hit: Mapped[str] = mapped_column(String(256), default="")         # EXIF stock-id 命中
    final_score: Mapped[float] = mapped_column(Float, default=0.0)         # sim×geo + 元数据/水印加分
    risk_level: Mapped[str] = mapped_column(String(16), default="low")
    rationale: Mapped[str] = mapped_column(Text, default="")               # 给法务读的判定依据
    candidate_brand: Mapped[str] = mapped_column(String(128), default="")  # 命中的是哪个品牌的参照
    trace: Mapped[dict] = mapped_column(JSON, default=dict)                # agent 工具序列回放
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.now)

    __table_args__ = (Index("ix_evidence_element_risk", "element_id", "risk_level"),)


class Review(Base):
    """人工复核 —— RL 的唯一可信 reward 源（§7-③）。"""

    __tablename__ = "review"

    review_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    element_id: Mapped[str] = mapped_column(String(64), index=True)
    category: Mapped[str] = mapped_column(String(32), default="", index=True)  # RL 分桶键
    action: Mapped[str] = mapped_column(String(32))          # confirm|false_positive|missed
    reviewer: Mapped[str] = mapped_column(String(64), default="")
    at: Mapped[datetime] = mapped_column(DateTime, default=datetime.now)
    note: Mapped[str] = mapped_column(Text, default="")


class ModelVer(Base):
    """模型版本注册表：换 embedding 必须全量重刷向量库，有 registry 才能 A/B 与回滚。"""

    __tablename__ = "model_ver"

    registry_key: Mapped[str] = mapped_column(String(64), primary_key=True)  # embed_dino 等
    model_id: Mapped[str] = mapped_column(String(128))
    dim: Mapped[int] = mapped_column(Integer, default=0)
    metric: Mapped[str] = mapped_column(String(16), default="")
    version: Mapped[str] = mapped_column(String(64))
    is_stub: Mapped[bool] = mapped_column(Boolean, default=True)   # 伪代码实现（未加载权重）
    is_active: Mapped[bool] = mapped_column(Boolean, default=True)
    registered_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.now)


class AgentTrace(Base):
    """Agent 过程留痕（护栏第 4 条：工具序列 + 中间候选图全进 CSV 可回放）。"""

    __tablename__ = "agent_trace"

    trace_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    run_id: Mapped[str] = mapped_column(String(64), index=True, default="")
    element_id: Mapped[str] = mapped_column(String(64), index=True)
    round: Mapped[int] = mapped_column(Integer, default=1)
    tool: Mapped[str] = mapped_column(String(64))
    input: Mapped[dict] = mapped_column(JSON, default=dict)
    observed: Mapped[dict] = mapped_column(JSON, default=dict)
    judgement: Mapped[str] = mapped_column(Text, default="")
    cost_ms: Mapped[int] = mapped_column(Integer, default=0)
    engine: Mapped[str] = mapped_column(String(16), default="langgraph")
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.now)


class BuildQueue(Base):
    """并发抢占队列（状态权威在此；`submitting` 卡住判 unknown 且**不自动重试**）。"""

    __tablename__ = "build_queue"

    task_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    batch_id: Mapped[str] = mapped_column(String(64), index=True, default="")
    asset_id: Mapped[str] = mapped_column(String(64), index=True, default="")
    stage: Mapped[str] = mapped_column(String(32), default="decompose")  # decompose|embed|search|graph
    state: Mapped[str] = mapped_column(String(16), default="queued", index=True)  # queued|submitting|done|unknown
    worker: Mapped[str] = mapped_column(String(128), default="")
    lease_until: Mapped[datetime] = mapped_column(DateTime, nullable=True)
    attempts: Mapped[int] = mapped_column(Integer, default=0)
    error: Mapped[str] = mapped_column(Text, default="")
    update_time: Mapped[datetime] = mapped_column(DateTime, default=datetime.now, onupdate=datetime.now)

    __table_args__ = (Index("ix_queue_state_lease", "state", "lease_until"),)
