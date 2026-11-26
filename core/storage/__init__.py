"""五账分立的接入层（§5）。每个模块只服务一类查询，一个都不合并：

  minio_client     像素账：原图/RGBA/mask/候选缩略图/CSV
  milvus_client    向量账：ANN 相似检索（COSINE + HNSW + 1024d + 标量过滤）
  openspg_client   关系账：四节点六边、多跳/复用/组合推理
  neo4j_client     关系账底层：只读多跳 + 写后核对 + per-db 只读账号
  keyword_store    词账：水印编号 / EXIF stock-id / 图库 ID 精确匹配
  llm_gateway      推理网关：语义层三处（可裁剪，不在关键路径）
  mineru_adapter   文档解析薄适配层（R6 协议不匹配）

未配置即进入 mock 模式：不连外网、不抛异常，但算法逻辑真实执行。
"""
from core.storage.keyword_store import keyword_store  # noqa: F401
from core.storage.llm_gateway import llm_gateway  # noqa: F401
from core.storage.milvus_client import vector_gateway  # noqa: F401
from core.storage.mineru_adapter import mineru_adapter  # noqa: F401
from core.storage.minio_client import minio_gateway  # noqa: F401
from core.storage.neo4j_client import neo4j_gateway  # noqa: F401
from core.storage.openspg_client import graph_gateway  # noqa: F401
