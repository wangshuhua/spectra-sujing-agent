"""关系账 schema —— 取证主图四节点 + 复用扩展节点 Material，六条边（§5.3）。

★ 节点口径：`Element / Source / License / Judgment` 是对外承诺的**取证主图四节点**
  （方案板 b3、案例图 c3）；`Material` 只在 `REUSED_IN`（元素复用于投放素材）
  这条边上出现，是"同源复用"闭环的扩展节点。
  `core/schema` 用 `PROVENANCE_NODE_TYPES` 声明前者，测试据此断言，不再两头各写一份。

★ 建图原则一句话：**图像字节永不进图**，进图的是元素的"身份"和"关系"。
   元素节点携带 `object_key`(→MinIO) 与 `vector_ref`(→Milvus) 两个引用。

★ R4 规避（现网被逼出"直连 Cypher 补写"的歪路）：
   OpenSPG `upsertVertex` 会**静默丢弃 schema 未声明属性**，且中文关系名未登记则不落库。
   所以本文件把**所有属性（含溯源字段 kg_task_id/kg_run_id）显式登记**，
   写入后由 `app/graph/writer.py` 做 count 核对，不允许绕过 schema 补写。
"""
from __future__ import annotations

from typing import Dict, List

from config import KG_PROVENANCE_FIELDS

# 所有节点共有的溯源属性（★ 必须登记 schema，杜绝 Cypher 补写）
_PROVENANCE_PROPS = [
    {"name": "kg_task_id", "type": "str", "desc": "产生该节点的任务 id（溯源第一维）"},
    {"name": "kg_run_id", "type": "str", "desc": "一次端到端跑的 id"},
    {"name": "batch_id", "type": "str", "desc": "批次 id"},
    {"name": "created_ts", "type": "long", "desc": "写入时间戳（epoch 秒）"},
    # 离线回填脚本（scripts/91）与主链路写入的区分标记。
    # ★ 不登记就会撞上 R4-1：写入前核对把 recon_by 剥掉 → 回填的边与链路写的边在账上
    #   长得一模一样，事后无法区分/回滚某一类边。所以它必须是 schema 的一等属性。
    {"name": "recon_by", "type": "str", "desc": "离线回填来源脚本；主链路写入不带此字段"},
]

NODE_TYPES: Dict[str, Dict[str, object]] = {
    "Element": {
        "desc": "元素（分解后的最小可反查单位）",
        "id_field": "element_id",
        "props": [
            {"name": "element_id", "type": "str", "desc": "主键"},
            {"name": "category", "type": "str", "desc": "五类闭集"},
            {"name": "asset_id", "type": "str", "desc": "所属素材"},
            {"name": "object_key", "type": "str", "desc": "→ MinIO（像素引用，**不放字节**）"},
            {"name": "vector_ref", "type": "str", "desc": "→ Milvus collection+pk"},
            {"name": "brand", "type": "str", "desc": "识别出的品牌"},
            {"name": "conf", "type": "double", "desc": "分解置信度"},
            {"name": "risk_level", "type": "str", "desc": "high|mid|low|manual"},
        ] + _PROVENANCE_PROPS,
    },
    "Source": {
        "desc": "来源（URL 归一化 / 图库素材 ID）",
        "id_field": "source_key",
        "props": [
            {"name": "source_key", "type": "str", "desc": "归一化 URL 或 <图库>#<素材ID>"},
            {"name": "source_url", "type": "str", "desc": "原始 URL"},
            {"name": "domain", "type": "str", "desc": "域名"},
            {"name": "domain_type", "type": "str", "desc": "copyright_stock|social|news|other"},
            {"name": "library_id", "type": "str", "desc": "图库素材编号（词账精确匹配对象）"},
        ] + _PROVENANCE_PROPS,
    },
    "License": {
        "desc": "许可（类型 + 范围）",
        "id_field": "license_key",
        "props": [
            {"name": "license_key", "type": "str", "desc": "如 RF-standard / RM-editorial"},
            {"name": "license_type", "type": "str", "desc": "RF|RF-RM|RM|unknown"},
            {"name": "scope", "type": "str", "desc": "许可范围文字（投放场景约束）"},
            {"name": "is_editorial_only", "type": "bool", "desc": "仅编辑用途"},
            {"name": "territory", "type": "str", "desc": "地域范围"},
            # 离线回填的许可缺口节点需要写明"这条缺口是怎么得出来的"。
            # 不登记 → 被 R4-1 剥掉 → 节点上只剩一句结论没有依据，等于给法务看不可核对的断言。
            {"name": "note", "type": "str", "desc": "该节点结论的推导依据/口径说明（可核对用）"},
        ] + _PROVENANCE_PROPS,
    },
    "Material": {
        "desc": "投放素材（元素被复用于哪个投放位/物料；同源复用的目标端）",
        "id_field": "material_id",
        "props": [
            {"name": "material_id", "type": "str", "desc": "主键（投放物料 id）"},
            {"name": "channel", "type": "str", "desc": "投放渠道（电商详情页/信息流/户外…）"},
            {"name": "campaign", "type": "str", "desc": "投放活动"},
            {"name": "launched_ts", "type": "long", "desc": "投放时间（判许可期覆盖用）"},
        ] + _PROVENANCE_PROPS,
    },
    "Judgment": {
        "desc": "人工判定（改判回写为判例）",
        "id_field": "judgment_id",
        "props": [
            {"name": "judgment_id", "type": "str", "desc": "主键"},
            {"name": "action", "type": "str", "desc": "confirm|false_positive|missed"},
            {"name": "reviewer", "type": "str", "desc": "复核人"},
            {"name": "rationale", "type": "str", "desc": "判定依据（给法务读）"},
            {"name": "at_ts", "type": "long", "desc": "判定时间"},
        ] + _PROVENANCE_PROPS,
    },
}

# 六类边（关系名用 ASCII，中文只作显示名 —— 现网实测未登记的中文关系名不落库）
EDGE_TYPES: Dict[str, Dict[str, object]] = {
    "FROM_SOURCE":     {"cn": "来自",     "src": "Element",  "dst": "Source",   "desc": "元素来自某来源"},
    "RESTRICTED_BY":   {"cn": "受限于",   "src": "Source",   "dst": "License",  "desc": "来源受某许可约束"},
    "JUDGED_AS":       {"cn": "判定为",   "src": "Element",  "dst": "Judgment", "desc": "元素被人工判定为"},
    "SAME_ORIGIN":     {"cn": "同源",     "src": "Element",  "dst": "Element",  "desc": "跨批次同源（图谱核心价值=复用）"},
    "REUSED_IN":       {"cn": "复用于",   "src": "Element",  "dst": "Material", "desc": "元素被复用于某投放素材"},
    "LICENSE_GAP":     {"cn": "缺口",     "src": "License",  "dst": "License",  "desc": "许可范围未覆盖投放场景"},
}

# 兜底图库：PG 边表 + 递归 CTE（≤3 跳足够；赛题推理只需 2 跳）。见 app/graph/pg_edge.py
PG_EDGE_TABLE_DDL = """
CREATE TABLE IF NOT EXISTS kg_edge (
    src      varchar(64)  NOT NULL,
    type     varchar(32)  NOT NULL,
    dst      varchar(64)  NOT NULL,
    props    jsonb        NOT NULL DEFAULT '{}'::jsonb,
    kg_run_id varchar(64) NOT NULL DEFAULT '',
    created_at timestamp  NOT NULL DEFAULT now(),
    PRIMARY KEY (src, type, dst)
);
CREATE INDEX IF NOT EXISTS ix_kg_edge_src_type ON kg_edge (src, type);
CREATE INDEX IF NOT EXISTS ix_kg_edge_dst_type ON kg_edge (dst, type);

-- 节点属性表：兜底模式下节点也落 PG，重启后子图查看不至于全空
CREATE TABLE IF NOT EXISTS kg_node (
    label      varchar(32)  NOT NULL,            -- 顶点类型（Element|Source|License|Material|Judgment）
    node_id    varchar(64)  NOT NULL,            -- 业务主键（element_id / source_key …）
    props      jsonb        NOT NULL DEFAULT '{}'::jsonb,
    kg_run_id  varchar(64)  NOT NULL DEFAULT '',
    created_at timestamp    NOT NULL DEFAULT now(),
    PRIMARY KEY (label, node_id)
);
CREATE INDEX IF NOT EXISTS ix_kg_node_run ON kg_node (kg_run_id);
"""

# 四条可演示推理（图谱唯一价值 = 复用）
REASONING_QUERIES: Dict[str, str] = {
    "跨批次同源": """
        MATCH (a:Element)-[:SAME_ORIGIN]-(b:Element)
        WHERE a.batch_id <> b.batch_id AND a.element_id = $element_id
        RETURN b.element_id, b.batch_id, b.object_key, b.risk_level
    """,
    "许可范围缺口": """
        MATCH (e:Element)-[:FROM_SOURCE]->(s:Source)-[:RESTRICTED_BY]->(l:License)
        WHERE e.element_id = $element_id
        OPTIONAL MATCH (l)-[:LICENSE_GAP]->(need:License)
        RETURN l.license_type, l.scope, need.license_key AS uncovered_scope
    """,
    "水印残留即第三方证据": """
        MATCH (e:Element)-[:FROM_SOURCE]->(s:Source)
        WHERE e.category = '水印文字' AND s.domain_type = 'copyright_stock'
        RETURN e.element_id, s.source_url, s.library_id
    """,
    "改判回写为判例": """
        MATCH (e:Element)-[:JUDGED_AS]->(j:Judgment)
        WHERE j.action IN ['false_positive','missed']
        RETURN e.category, collect(j.rationale)[0..20] AS precedents
    """,
}


# 取证主图四节点（对外口径；Material 为 REUSED_IN 的扩展节点，不在这四个里）
PROVENANCE_NODE_TYPES = ("Element", "Source", "License", "Judgment")


def all_registered_props() -> Dict[str, List[str]]:
    """给写入前的 schema 核对用（R4：写前先确认属性已登记）。"""
    return {name: [p["name"] for p in spec["props"]] for name, spec in NODE_TYPES.items()}


def provenance_fields() -> tuple:
    return KG_PROVENANCE_FIELDS
