"""素镜 SPECTRA · 统一配置模块

工程结构参照 secai_hr_manager_agent：所有配置集中在本模块，业务侧 `from config import X`。

设计纪律（对应《技术实现方案》章节）：
- §4.4 三级运行时：`HERMES_API_BASE` **缺省为空** → 默认走 LangGraph；显式配置才启用 Hermes。
  （刻意不照搬现网 config.py 的"默认硬指 99"——那是"想回退也回不去"的根因。）
- §3.2 维度锁 1024：视觉/文本 embedding 一律 1024，勿用 4096（超 pgvector 2000 维上限，R8）。
- §5 五账分立：每个存储一段配置，未配置即进入 mock 模式（可离线跑通全链路，不连外网）。
- §11 风险登记：R4/R6/R8 的规避点在本文件与对应模块注释里落注。
"""
from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

# dotenv 是可选依赖：业务节点（spectra-decompose 等）本来就靠环境变量/编排注入配置，
# 不该因为缺一个 .env 解析库而导入即崩。缺失时按"不读 .env、只用环境变量"处理并留一行提示。
try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - 仅在精简镜像里走到
    def load_dotenv(*_args, **_kwargs):
        return False

    if os.getenv("SPECTRA_ENV_FILE"):   # 明确指望 .env 却缺库 → 必须让人看见，别静默吞配置
        logger.warning("python-dotenv 未安装，已忽略 .env（当前只读进程环境变量）")

BASE_DIR = Path(__file__).resolve().parent

# ---------------------------------------------------------------------------
# .env 加载：.env 存在则用之；否则回退 .env.example（保证 clone 即跑，不连外网）
# ---------------------------------------------------------------------------
_ENV_FILE = BASE_DIR / ".env"
if not _ENV_FILE.exists():
    _ENV_FILE = BASE_DIR / ".env.example"
load_dotenv(_ENV_FILE, override=False)


def _s(key: str, default: str = "") -> str:
    v = os.getenv(key)
    return v.strip() if v is not None and v.strip() else default


def _i(key: str, default: int) -> int:
    try:
        return int(_s(key, str(default)))
    except ValueError:
        logger.warning("配置项 %s 不是合法整数，回退默认值 %s", key, default)
        return default


def _f(key: str, default: float) -> float:
    try:
        return float(_s(key, str(default)))
    except ValueError:
        logger.warning("配置项 %s 不是合法浮点数，回退默认值 %s", key, default)
        return default


def _b(key: str, default: bool = False) -> bool:
    v = _s(key, "true" if default else "false").lower()
    return v in ("1", "true", "yes", "y", "on")


def _csv(key: str) -> List[str]:
    return [x.strip() for x in _s(key).split(",") if x.strip()]


# ===========================================================================
# 服务本体
# ===========================================================================
SERVICE_NAME = _s("SERVICE_NAME", "spectra_sujing_agent")
SERVICE_PORT = _i("SERVICE_PORT", 8020)
ROOT_PATH = _s("ROOT_PATH", "/spectra-sujing-agent")
LOG_DIR = _s("LOG_DIR", str(BASE_DIR / "logs"))
LOG_FILE = _s("LOG_FILE", "spectra_sujing_agent.log")

# 运行环境：dev（默认，全 mock，可离线）/ qas / prd
APP_ENV = _s("APP_ENV", "dev")

# ===========================================================================
# ① 事实账 PostgreSQL（唯一事实源：batch/asset/element/evidence/review/model_ver/agent_trace/build_queue）
#    未配 PG 时回退本地 SQLite，保证"代码先跑起来"（用户要求：连通性后议）
# ===========================================================================
PG_HOST = _s("PG_HOST")
PG_PORT = _i("PG_PORT", 5432)
PG_DATABASE = _s("PG_DATABASE", "spectra")
PG_USER = _s("PG_USER")
PG_PASSWORD = _s("PG_PASSWORD")
PG_SCHEMA = _s("PG_SCHEMA", "public")
SQLITE_FALLBACK = _s("SQLITE_FALLBACK", str(BASE_DIR / "files" / "spectra_dev.sqlite3"))

if PG_HOST and PG_USER:
    DATABASE_URL = (
        f"postgresql+psycopg2://{PG_USER}:{PG_PASSWORD}@{PG_HOST}:{PG_PORT}/{PG_DATABASE}"
    )
else:
    DATABASE_URL = _s("DATABASE_URL", f"sqlite:///{SQLITE_FALLBACK}")
    logger.warning(
        "PG_HOST/PG_USER 未配置 → 事实账回退 SQLite（%s）。仅用于本地开发/冒烟，生产必须指 PG。",
        DATABASE_URL,
    )

DB_CONFIG: Dict[str, Any] = {
    "database_url": DATABASE_URL,
    "schema": PG_SCHEMA,
}

# ===========================================================================
# ② 像素账 MinIO（原图 / 元素 RGBA / mask / 命中缩略图 / 导出 CSV）
#    key = sha256 前 2 位分片 + 内容哈希 → 天然幂等去重（§5.1）
# ===========================================================================
MINIO_ENDPOINT = _s("MINIO_ENDPOINT")            # 例 10.x.x.x:9000
MINIO_ACCESS_KEY = _s("MINIO_ACCESS_KEY")
MINIO_SECRET_KEY = _s("MINIO_SECRET_KEY")
MINIO_SECURE = _b("MINIO_SECURE", False)
MINIO_BUCKET_ORIGINALS = _s("MINIO_BUCKET_ORIGINALS", "sj-originals")
MINIO_BUCKET_ELEMENTS = _s("MINIO_BUCKET_ELEMENTS", "sj-elements")
MINIO_BUCKET_CROPS = _s("MINIO_BUCKET_CROPS", "sj-crops")       # Agent 重裁产物，7 天 GC
MINIO_BUCKET_REPORTS = _s("MINIO_BUCKET_REPORTS", "sj-reports")
CROPS_TTL_DAYS = _i("CROPS_TTL_DAYS", 7)
# 未配置 endpoint → 落本地文件系统的 mock 模式
MINIO_MOCK_DIR = _s("MINIO_MOCK_DIR", str(BASE_DIR / "files" / "minio_mock"))

# ===========================================================================
# ③ 向量账 Milvus 2.5.10（复用现网实例）
#    COSINE + HNSW(M=24, efConstruction=200) / search ef=64；维度锁 1024
# ===========================================================================
MILVUS_URI = _s("MILVUS_URI")                     # 例 http://milvus.internal:19530
MILVUS_HOST = _s("MILVUS_HOST")
MILVUS_PORT = _i("MILVUS_PORT", 19530)
MILVUS_TOKEN = _s("MILVUS_TOKEN")                 # user:password
MILVUS_DB = _s("MILVUS_DB", "spectra")            # 现网：database 与业务账号一一对应
VECTOR_DIM = _i("VECTOR_DIM", 1024)               # ★ 维度锁 1024（R8）
VECTOR_METRIC = _s("VECTOR_METRIC", "COSINE")     # ★ 不是 L2（§5.2）
HNSW_M = _i("HNSW_M", 24)
HNSW_EF_CONSTRUCTION = _i("HNSW_EF_CONSTRUCTION", 200)
HNSW_EF = _i("HNSW_EF", 64)
# collection 命名与方案 §5.2 表格严格一致
COLL_DINO = _s("COLL_DINO", "sj_dino_element")
COLL_CLIP = _s("COLL_CLIP", "sj_clip_element")
COLL_LOGO = _s("COLL_LOGO", "sj_logo_reg")
# 未配 MILVUS_URI/HOST → 进程内 numpy 暴力检索 mock
MILVUS_MOCK_DIR = _s("MILVUS_MOCK_DIR", str(BASE_DIR / "files" / "milvus_mock"))
# 向量账后端：milvus（复用现网）| pgvector（≤100 万条兜底，省一个组件）| mock（默认，本地 numpy）
VECTOR_BACKEND = _s("VECTOR_BACKEND", "mock").lower()

# ===========================================================================
# ④ 关系账 OpenSPG + Neo4j（四节点六边；图像字节永不进图）
# ===========================================================================
OPENSPG_BASE = _s("OPENSPG_BASE")                  # 例 http://openspg.internal:8887
OPENSPG_PROJECT = _s("OPENSPG_PROJECT", "spectra")
OPENSPG_USER = _s("OPENSPG_USER")
OPENSPG_PASSWORD = _s("OPENSPG_PASSWORD")
# 现网坑 R4：upsertVertex 会**静默丢弃 schema 未声明属性** → 本项目所有属性先登记 schema，
# 写入后用 count_run_tagged() 式核对；不允许"直连 Cypher 补写"这条歪路。
OPENSPG_VERIFY_AFTER_WRITE = _b("OPENSPG_VERIFY_AFTER_WRITE", True)

# 关系账后端：openspg（现网封装，默认尝试）| neo4j（去封装直连）| mock（内存图，未配即降级）
GRAPH_BACKEND = _s("GRAPH_BACKEND", "openspg").lower()
NEO4J_URI = _s("NEO4J_URI")                        # 例 bolt://neo4j.internal:7687
NEO4J_USER = _s("NEO4J_USER")
NEO4J_PASSWORD = _s("NEO4J_PASSWORD")
NEO4J_DATABASE = _s("NEO4J_DATABASE", "spectra")   # 企业版 multi-database，一 project 一 db
# ★ 溯源字段登记进 schema（不照搬现网 workaround）。
#   这四个是**所有节点与边共有**的溯源属性；元素自身的定位靠 Element 节点的
#   `element_id` 主键 + 六边的起终点，不重复登记成共有属性（否则 /graph/schema
#   对前端承诺了一个"每个节点都有 element_id"，实际写入方给不出来）。
KG_PROVENANCE_FIELDS = ("kg_task_id", "kg_run_id", "batch_id", "created_ts")

# ===========================================================================
# ⑤ 词账 PG tsvector / ES（水印编号、EXIF 字段、图库 ID 精确匹配）
# ===========================================================================
ES_HOSTS = _csv("ES_HOSTS")
ES_INDEX = _s("ES_INDEX", "spectra_keyword")
KEYWORD_BACKEND = _s("KEYWORD_BACKEND", "pg_tsvector")   # pg_tsvector | es

# ===========================================================================
# ⑥ 队列：状态权威在 PG（build_queue），Redis 只当就绪指针；默认 6 并发（§9）
# ===========================================================================
REDIS_URL = _s("REDIS_URL")
REDIS_PREFIX = _s("REDIS_PREFIX", "spectra")
BUILD_CONCURRENCY = _i("BUILD_CONCURRENCY", 6)
BUILD_LEASE_SECONDS = _i("BUILD_LEASE_SECONDS", 300)
# submitting 卡住 → 判 unknown，**不自动重试**（§8 层间契约）
BUILD_STALE_SECONDS = _i("BUILD_STALE_SECONDS", 600)

# ===========================================================================
# ⑦ LLM 推理网关（OpenAI 兼容）
# ===========================================================================
# OpenAI 兼容网关。★ 无默认值：地址属于环境私有信息，必须由 .env 显式给出，
# 空值时 llm_gateway 走离线兜底（R9 无公网/无 GPU 形态本来就要能跑）。
LLM_API_BASE = _s("LLM_API_BASE")
LLM_API_KEY = _s("LLM_API_KEY")
# 用实名模型，不用 fast 这类不透明别名（现网经验：否则无法做质量对比与归因）
LLM_MODEL = _s("LLM_MODEL", "qwen3-32b")
VLM_MODEL = _s("VLM_MODEL", "qwen2.5-vl-7b")
LLM_TIMEOUT = _f("LLM_TIMEOUT", 60.0)
LLM_ENABLED = _b("LLM_ENABLED", False)      # dev 默认关闭 → 语义层走 stub，主链路零影响

# Embedding（文本侧：证据文本 / 合规说明 / 授权条款检索）—— bge-m3 1024d
EMBED_MODEL = _s("EMBED_MODEL", "bge-m3")
EMBED_DIM = _i("EMBED_DIM", 1024)

# ===========================================================================
# ⑧ MinerU 4.0.5（R6：只有 /v1/parse/jobs，与 RAGFlow 期望的 /file_parse 不匹配）
# ===========================================================================
MINERU_BASE = _s("MINERU_BASE")
MINERU_API_KEY = _s("MINERU_API_KEY")
MINERU_JOBS_PATH = _s("MINERU_JOBS_PATH", "/v1/parse/jobs")
# 兼容层：对外暴露 POST /file_parse，内部转调 /v1/parse/jobs（已验证的薄适配层）
MINERU_COMPAT_PATH = _s("MINERU_COMPAT_PATH", "/file_parse")

# ===========================================================================
# ⑨ Agent 运行时（§4.4 三级：langgraph 默认 → hermes 可选 → 降级转人工）
# ===========================================================================
# ★ 关键工程决策：默认 langgraph，**不要**默认 hermes
AGENT_ENGINE = _s("AGENT_ENGINE", "langgraph").lower()
HERMES_API_BASE = _s("HERMES_API_BASE").rstrip("/")       # 留空 = 不启用 Hermes
HERMES_API_BASES_RAW = _s("HERMES_API_BASES")             # 逗号分隔多节点，优先于单节点
HERMES_NODE_COOLDOWN = _i("HERMES_NODE_COOLDOWN", 60)     # 失败节点冷却秒数
HERMES_PROFILE = _s("HERMES_PROFILE", "hermes-agent")  # 智能体身份（gateway 形态下 = model 字段）
HERMES_TASK_TIMEOUT = _i("HERMES_TASK_TIMEOUT", 1800)
HERMES_READ_STALL_TIMEOUT = _i("HERMES_READ_STALL_TIMEOUT", 300)
# Hermes 有两种部署形态，协议完全不同（11-30 在 153 实测校准）：
#   gateway  : OpenAI 兼容网关。POST {base}/v1/chat/completions + Bearer，SSE 用 stream=true
#              → 153 现网 /root/sw/hermes-spectra 即此形态（agent v0.22.5，8642 端口）
#   session  : 三段式 WebUI BFF。/api/session/new → /api/chat/start → /api/chat/stream
#              + cookie hermes_profile=<profile>，profile 才是智能体
# 留空 = auto：先探 /health（gateway 特征），再退到 /api/profiles。
HERMES_MODE = _s("HERMES_MODE", "auto").lower()
HERMES_API_KEY = _s("HERMES_API_KEY")          # gateway 形态的 Bearer = API_SERVER_KEY
HERMES_HEALTH_PATH = _s("HERMES_HEALTH_PATH", "/health")

# Agent 四条护栏（§4.2，与方案板 b5 / D1 深色面板口径一致）
AGENT_MAX_ROUNDS_PER_ELEMENT = _i("AGENT_MAX_ROUNDS_PER_ELEMENT", 3)
AGENT_MAX_SECONDS_PER_IMAGE = _f("AGENT_MAX_SECONDS_PER_IMAGE", 15.0)
AGENT_BATCH_SLA_SECONDS = _f("AGENT_BATCH_SLA_SECONDS", 180.0)      # 50 张 ≤ 3min
AGENT_TIMEOUT_ACTION = _s("AGENT_TIMEOUT_ACTION", "to_human")       # 超时降级转人工，不硬撑出结论

# ===========================================================================
# ⑩ 混合检索超参（§6）
# ===========================================================================
RECALL_TOP_K = _i("RECALL_TOP_K", 20)             # 每路 top-K
RRF_K = _i("RRF_K", 60)                           # RRF k=60
GRAY_BAND_LOW = _f("GRAY_BAND_LOW", 0.70)         # 灰色带下界 → 交 Agent
GRAY_BAND_HIGH = _f("GRAY_BAND_HIGH", 0.90)       # 灰色带上界
GEO_INLIER_MIN = _f("GEO_INLIER_MIN", 0.30)       # 几何一致率下限
GEO_MATCH_MIN = _i("GEO_MATCH_MIN", 12)           # 特征点匹配对数下限（举证）
METADATA_BONUS = _f("METADATA_BONUS", 0.05)       # 元数据（EXIF/stock-id）加分
WATERMARK_BONUS = _f("WATERMARK_BONUS", 0.08)     # 水印编号命中加分
# 三级判定阈值冷启动：一律 0.85 偏保守（宁可多报）—— RL 侧按类别分桶在线更新
RISK_HIGH_TH = _f("RISK_HIGH_TH", 0.85)
RISK_MID_TH = _f("RISK_MID_TH", 0.70)

# ===========================================================================
# ⑪ 强化学习（§7 Bandit，不是训模型）
# ===========================================================================
RL_BACKEND = _s("RL_BACKEND", "linucb")           # linucb | thompson
RL_ALPHA = _f("RL_ALPHA", 1.0)                    # LinUCB 探索系数
RL_THRESHOLD_LR = _f("RL_THRESHOLD_LR", 0.02)     # 分桶阈值在线学习率
RL_THRESHOLD_CLIP = (0.60, 0.95)                  # 阈值安全区间

# ===========================================================================
# ⑫ 多模态模型：本轮全部用伪代码替代（用户明确要求不下载权重）
# ===========================================================================
# 真实权重就位后置 True，并把 stub_*.py 换成实现（core/models/README.md）
MODELS_STUB = _b("MODELS_STUB", True)
DEVICE = _s("DEVICE", "cpu")                      # cuda | cpu（CPU 兜底路线 R9）
STUB_SEED = _i("STUB_SEED", 20261126)             # 伪 embedding 可复现的种子基

# --- 真实模型服务（153 实测已起）：按能力位分基址，逐能力位开关 ---------------------
# 与全局 MODELS_STUB 的关系：全局开关是"总闸"，单个能力位配了 BASE 且未显式关闭时，
# 该能力位走真实服务，其余仍走 stub —— 这样能一个卡点一个卡点地摘掉伪代码，
# 而不是"一次性全开→哪里都不可信"。
MODEL_SERVICE_TIMEOUT = _f("MODEL_SERVICE_TIMEOUT", 30.0)

# 先取原始值再定义开关：本模块按行执行，被默认值引用的名字必须**先于**引用存在
# （踩过一次：`bool(EMBED_BASE)` 写在 EMBED_BASE 定义之前 → 模块级 NameError，导入即崩）
_EMBED_BASE_RAW = _s("EMBED_BASE").rstrip("")      # spectra-embed :8092（DINOv2 + Chinese-CLIP）
_LOFTR_BASE_RAW = _s("LOFTR_BASE").rstrip("")      # spectra-loftr（几何校验，权重可达后启用）
EMBED_BASE = _EMBED_BASE_RAW
LOFTR_BASE = _LOFTR_BASE_RAW
EMBED_USE_REAL = _b("EMBED_USE_REAL", bool(_EMBED_BASE_RAW))
LOFTR_USE_REAL = _b("LOFTR_USE_REAL", bool(_LOFTR_BASE_RAW))

# 文本表征 bge-m3：独立基址（网关或本地推理），未配就是 stub —— 不蹭双塔的文本塔
_TEXT_EMBED_BASE_RAW = _s("TEXT_EMBED_BASE").rstrip("/")
TEXT_EMBED_BASE = _TEXT_EMBED_BASE_RAW
TEXT_EMBED_USE_REAL = _b("TEXT_EMBED_USE_REAL", bool(_TEXT_EMBED_BASE_RAW))

# 检测 / 分割：153 上 spectra-gdino(:8091) 与 spectra-sam(:8090) 已用真权重跑通。
# ★ 这两路是"检索召不回真品牌"的真凶：stub 检测器不看像素，把 logo 框划在白底上，
#   于是元素子图 = 纯白，真双塔算出的向量彼此高度相似、真参照一条都召不回
#   （详见 core/models/http_vision.py 头注的实测数据）。
# 默认关：没配 BASE 就是 stub（不假装真跑）。配了 BASE 且未显式关闭 → 该能力位走真服务。
_DETECTOR_BASE_RAW = _s("DETECTOR_BASE").rstrip("/")
_SEGMENTER_BASE_RAW = _s("SEGMENTER_BASE").rstrip("/")
DETECTOR_BASE = _DETECTOR_BASE_RAW
SEGMENTER_BASE = _SEGMENTER_BASE_RAW
DETECTOR_USE_REAL = _b("DETECTOR_USE_REAL", bool(_DETECTOR_BASE_RAW))
SEGMENTER_USE_REAL = _b("SEGMENTER_USE_REAL", bool(_SEGMENTER_BASE_RAW))
# 检测阈值：0.25/0.25 是 153 上真服务实测口径（logo_nike 的 brand logo 框 score=0.56，
# 真水印文字框在 0.26~0.34）。再低会把白底噪声框放进来，再高会漏小 logo。
DETECTOR_BOX_THRESHOLD = _f("DETECTOR_BOX_THRESHOLD", 0.25)
DETECTOR_TEXT_THRESHOLD = _f("DETECTOR_TEXT_THRESHOLD", 0.25)

# 各能力位注册表（registry_key → 模型标识），写入 model_ver 表防"换模型串味"
MODEL_REGISTRY: Dict[str, Dict[str, Any]] = {
    "detector":   {"model_id": "grounding_dino_1_5", "dim": 0,    "metric": "",       "version": "1.5.0-stub"},
    "segmenter":  {"model_id": "sam2_hiera_base_plus", "dim": 0,   "metric": "",       "version": "2.0.0-stub"},
    "ocr":        {"model_id": "ppocr_v5",            "dim": 0,    "metric": "",       "version": "5.0.0-stub"},
    "body":       {"model_id": "peopleserif",         "dim": 0,    "metric": "",       "version": "1.0.0-stub"},
    "embed_dino": {"model_id": "dinov2_vitl14_reg",   "dim": 1024, "metric": "COSINE", "version": "1.0.0-stub"},
    "embed_clip": {"model_id": "chinese_clip_vit_h14", "dim": 1024, "metric": "COSINE", "version": "1.0.0-stub"},
    "embed_text": {"model_id": EMBED_MODEL,           "dim": EMBED_DIM, "metric": "COSINE", "version": "1.0.0-stub"},
    "matcher":    {"model_id": "efficient_loftr",     "dim": 0,    "metric": "",       "version": "1.0.0-stub"},
}


def _capability_real(registry_key: Optional[str]) -> bool:
    """某个能力位是否已接真实服务（逐能力位上报，别让 is_stub 一刀切说谎）。"""
    if not registry_key:
        return False
    # 注意 embed_text 是 bge-m3（文本侧），与 spectra-embed 的双塔是两个东西：
    # 双塔服务里的文本塔属于 **CLIP**（embed_clip.embed_text），不能拿来冒充 bge-m3。
    if registry_key in ("embed_dino", "embed_clip"):
        return EMBED_USE_REAL and bool(EMBED_BASE)
    if registry_key == "embed_text":
        return TEXT_EMBED_USE_REAL and bool(TEXT_EMBED_BASE)
    if registry_key == "matcher":
        return LOFTR_USE_REAL and bool(LOFTR_BASE)
    if registry_key == "detector":
        return DETECTOR_USE_REAL and bool(DETECTOR_BASE)
    if registry_key == "segmenter":
        return SEGMENTER_USE_REAL and bool(SEGMENTER_BASE)
    return False


def is_real_capability(registry_key: str) -> bool:
    return _capability_real(registry_key)

# 五类元素（L2 分解产出闭集）
ELEMENT_CATEGORIES = ("背景图", "人物", "商品", "标识", "水印文字")


def hermes_enabled() -> bool:
    """只有显式配了 HERMES_API_BASE(S) 才启用 Hermes（§4.5-3）。"""
    return bool(HERMES_API_BASE or _csv("HERMES_API_BASES"))


def resolve_engine(agent_id: Optional[str] = None) -> str:
    """返回本次实际使用的 Agent 引擎：hermes / langgraph / manual。

    与现网差异：现网 resolve_engine 默认硬指 99 且会静默回退；这里
    「未配置就是不启用」，不做无解释的静默升级/降级。
    """
    want = (agent_id and _s(f"AGENT_ENGINE_FOR_{agent_id}", AGENT_ENGINE)) or AGENT_ENGINE
    if want == "hermes":
        if hermes_enabled():
            return "hermes"
        logger.warning(
            "AGENT_ENGINE=hermes 但 HERMES_API_BASE(S) 未配置 → 降级 langgraph（不静默指向不存在的节点）"
        )
        return "langgraph"
    return want or "langgraph"


def mock_mode() -> Dict[str, bool]:
    """各存储是否处于 mock 模式（供 /healthz 与冒烟脚本如实上报，避免"假装连通"）。"""
    return {
        "postgres": bool(PG_HOST and PG_USER),
        "minio": bool(MINIO_ENDPOINT),
        "milvus": bool(MILVUS_URI or MILVUS_HOST),
        "openspg": bool(OPENSPG_BASE),
        "neo4j": bool(NEO4J_URI),
        "redis": bool(REDIS_URL),
        "llm_gateway": bool(LLM_ENABLED and LLM_API_KEY),
        "mineru": bool(MINERU_BASE),
        "hermes": hermes_enabled(),
        "models_real": not MODELS_STUB,
    }
