"""Milvus collection 定义（§5.2，与方案表格逐字段一致）。

三个 collection：
  sj_dino_element  主键 element_id  emb 1024 COSINE   —— 召回主力（DINOv2）
  sj_clip_element  主键 element_id  emb 1024 COSINE   —— 召回补集（Chinese-CLIP，+text_queryable）
  sj_logo_reg      主键 logo_id     emb 1024 COSINE   —— logo/商标自注册库（20k few-shot）

★ 三条不可改的口径：
1. metric = **COSINE**（不是 L2）—— DINOv2/CLIP 输出归一化向量，选错度量整体掉点，压测报告需显式记录；
2. dim = **1024**（R8：4096 超 pgvector 上限，且换维度=重建索引）；
3. HNSW `M=24, efConstruction=200`，search `ef=64`；**别上 DiskANN**（本规模更慢更吃盘）。

标量过滤字段是"组合化检索"能落地的前提：
    expr = 'category == "背景图" and is_copyright_stock == True and crop_ratio > 0.05'
"""
from __future__ import annotations

from typing import Dict, List

from config import (
    COLL_CLIP,
    COLL_DINO,
    COLL_LOGO,
    HNSW_EF,
    HNSW_EF_CONSTRUCTION,
    HNSW_M,
    VECTOR_DIM,
    VECTOR_METRIC,
)

# 元素类 collection 共有的标量过滤字段
_ELEMENT_SCALARS = [
    ("category", "VARCHAR", 32),
    ("brand", "VARCHAR", 128),
    ("batch_id", "VARCHAR", 64),
    ("source_domain", "VARCHAR", 256),
    ("is_copyright_stock", "BOOL", None),
    ("crop_ratio", "FLOAT", None),
    ("license_status", "VARCHAR", 32),
    ("created_ts", "INT64", None),
    # 来源标记：这条向量是不是伪代码时期写入的。**必须落库** —— 索引里的 emb
    # 恒为 dim 维（伪向量多出的标记维在写入时被砍掉），事后从向量内容判不出真伪，
    # 于是"接真模型后拿真向量查伪向量"会全员不命中（详见 VectorGateway.stored_vector_is_pseudo）。
    # Milvus collection 开了 dynamic field，旧 collection 无需重建即可写入本字段。
    ("pseudo", "BOOL", None),
    # 参照物的可核对来源（图库详情页 URL）。
    # element 事实账表**没有** source_url 这一列，而检索证据必须能给出
    # "这条命中来自哪个图库的哪张图"（法务要能点开核对）→ 底库入库时
    # 就地写进向量标量，检索侧随 meta 一起带出。普通批次元素留空。
    ("source_url", "VARCHAR", 1024),
    # 候选身份位：底库品牌参照 = True，业务批次元素 = False。
    # 检索按这个位把"底库命中"和"图库命中"分路（见 retrieval.service.reference_recall）。
    ("is_reference", "BOOL", None),
]

LOGO_SCALARS = [
    ("brand", "VARCHAR", 128),
    ("reg_no", "VARCHAR", 64),
    ("class", "VARCHAR", 32),
    ("region", "VARCHAR", 64),
]

INDEX_PARAMS = {
    "index_type": "HNSW",
    "metric_type": VECTOR_METRIC,          # COSINE
    "params": {"M": HNSW_M, "efConstruction": HNSW_EF_CONSTRUCTION},
}
SEARCH_PARAMS = {"metric_type": VECTOR_METRIC, "params": {"ef": HNSW_EF}}


def _schema_fields(pk_name: str, extra_scalars: List[tuple]) -> List[Dict[str, object]]:
    fields: List[Dict[str, object]] = [
        {"name": pk_name, "dtype": "VARCHAR", "max_length": 64, "is_primary": True,
         "description": "element_id / logo_id（与 PG 共同主键，§5.5）"},
        {"name": "emb", "dtype": "FLOAT_VECTOR", "dim": VECTOR_DIM,
         "description": f"{VECTOR_DIM}d 归一化向量（维度锁死，R8）"},
    ]
    for name, dtype, size in extra_scalars:
        f: Dict[str, object] = {"name": name, "dtype": dtype}
        if size:
            f["max_length"] = size
        fields.append(f)
    return fields


COLLECTIONS: Dict[str, Dict[str, object]] = {
    COLL_DINO: {
        "pk": "element_id",
        "fields": _schema_fields("element_id", _ELEMENT_SCALARS),
        "partition_keys": ["batch_id", "category"],   # 按批次删除秒级 + 分类别检索策略
        "note": "DINOv2 全局表征：抗裁剪/调色/遮挡，召回主力",
    },
    COLL_CLIP: {
        "pk": "element_id",
        "fields": _schema_fields("element_id", _ELEMENT_SCALARS + [("text_queryable", "BOOL", None)]),
        "partition_keys": ["batch_id", "category"],
        "note": "Chinese-CLIP 跨模态：文搜图兜底、仿冒字标、矢量重绘",
    },
    COLL_LOGO: {
        "pk": "logo_id",
        "fields": _schema_fields("logo_id", LOGO_SCALARS),
        "partition_keys": ["brand"],
        "note": "商标自注册库（种子池主线；外部反查不可用 R1）",
    },
}

# 混合过滤表达式模板（"组合化检索"的可落地形态）
FILTER_TPL_CATEGORY_STOCK = 'category == "{category}" and is_copyright_stock == True and crop_ratio > 0.05'
FILTER_TPL_BATCH = 'batch_id == "{batch_id}"'
FILTER_TPL_BRAND = 'brand == "{brand}" and license_status != "cleared"'

# 现网部署坑（R5）—— 建库前 checklist
DEPLOY_CHECKLIST = {
    "vm.max_map_count": {"need": 262144, "observed_on_prod": 65530},
    "vm.overcommit_memory": {"need": 1},
    "ulimit -n": {"need": 65535, "observed_on_prod": 1024},
    "docker_registry": "内网镜像仓库（现网 Docker Hub 超时不可达，需走公司镜像源）",
    "acl": "database 与业务账号一一对应 + <db>_admin 角色；业务账号在 default 库建集合会 PERMISSION_DENIED",
    "change_note": "改内核参数需重启 Milvus，约 1 分钟",
}


def create_statements() -> List[str]:
    """生成可读的建库语句清单（给 DBA 审阅 / 文档附录）。"""
    out: List[str] = []
    for name, spec in COLLECTIONS.items():
        cols = [f"  {f['name']} {f['dtype']}"
                + (f"({f.get('max_length') or f.get('dim')})" if f.get("max_length") or f.get("dim") else "")
                + (" PRIMARY" if f.get("is_primary") else "")
                for f in spec["fields"]]
        out.append(
            f"-- {name}: {spec['note']}\n"
            f"CREATE COLLECTION {name} (\n" + ",\n".join(cols) + "\n)"
            f"  PARTITION KEY ({', '.join(spec['partition_keys'])})\n"
            f"  INDEX emb USING HNSW (M={HNSW_M}, efConstruction={HNSW_EF_CONSTRUCTION})\n"
            f"  METRIC {VECTOR_METRIC}  SEARCH ef={HNSW_EF};"
        )
    return out
