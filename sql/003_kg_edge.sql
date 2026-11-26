-- ===========================================================================
-- 003_kg_edge.sql —— 图谱兜底边表（GRAPH_BACKEND 无 OpenSPG/Neo4j 时用）
-- ===========================================================================
-- 定位：这不是"替代 OpenSPG 的图数据库"，而是**保证演示与离线兜底能出结果**的
-- 一张边表 + 递归 CTE（≤3 跳；赛题四条推理最多 2 跳）。实现见 app/graph/pg_edge.py。
--
-- ★ 为什么边名一律 ASCII 大写蛇形（R4）：中文关系名在 OpenSPG schema 注册、
--   Neo4j 标签、PG 值三处编码/引号规则各不相同，实测踩过"写进去查不出来"。
--   中文名只存在于 core/schema/graph_schema.py 的 `cn` 字段，用于展示。
-- ★ 为什么图像字节永不进图：Element 节点只带 object_key(MinIO) + vector_ref(Milvus)。
--   把 base64 塞进图库 = 用图库当对象存储，成本与性能都会当场爆炸。
-- ★ 溯源四字段（kg_task_id / kg_run_id / batch_id / element_id）在**写入时**由
--   app/graph/writer.py 登记进 schema 并随边落库，禁止事后直连 Cypher 手补
--   —— 手补一次，"这条边是哪次跑出来的"就永久对不上台账。
--
-- DDL 单一来源：core/schema/graph_schema.py::PG_EDGE_TABLE_DDL（与本文件同内容）。
-- 改任意一处必须同步另一处，否则代码建表与 DBA 工单会长出两套 schema。
-- ===========================================================================

CREATE TABLE IF NOT EXISTS kg_edge (
    src         varchar(64)  NOT NULL,
    type        varchar(32)  NOT NULL,               -- FROM_SOURCE|RESTRICTED_BY|JUDGED_AS|SAME_ORIGIN|REUSED_IN|LICENSE_GAP
    dst         varchar(64)  NOT NULL,
    props       jsonb        NOT NULL DEFAULT '{}'::jsonb,
    kg_run_id   varchar(64)  NOT NULL DEFAULT '',    -- 溯源：哪一次端到端跑出来的
    created_at  timestamp    NOT NULL DEFAULT now(),
    PRIMARY KEY (src, type, dst)
);
CREATE INDEX IF NOT EXISTS ix_kg_edge_src_type ON kg_edge (src, type);
CREATE INDEX IF NOT EXISTS ix_kg_edge_dst_type ON kg_edge (dst, type);

COMMENT ON TABLE kg_edge IS '图谱兜底边表（六边 ASCII 闭集）；正式图库为 OpenSPG，只读旁路为 Neo4j';

-- 节点属性表：兜底模式下节点也落 PG，这样重启后子图查看不至于全空
CREATE TABLE IF NOT EXISTS kg_node (
    label       varchar(32)  NOT NULL,               -- 顶点类型 Element|Source|License|Material|Judgment
    node_id     varchar(64)  NOT NULL,               -- 业务主键（element_id / source_key / license_key …）
    props       jsonb        NOT NULL DEFAULT '{}'::jsonb,
    kg_run_id   varchar(64)  NOT NULL DEFAULT '',
    created_at  timestamp    NOT NULL DEFAULT now(),
    PRIMARY KEY (label, node_id)
);
CREATE INDEX IF NOT EXISTS ix_kg_node_run ON kg_node (kg_run_id);

-- ---------------------------------------------------------------------------
-- 2 跳遍历模板（app/graph/pg_edge.py::traverse 用的就是这个形状）
-- ---------------------------------------------------------------------------
--   WITH RECURSIVE walk AS (
--     SELECT :start::varchar AS node, 0 AS depth, ARRAY[:start::varchar] AS path
--     UNION ALL
--     SELECT CASE WHEN e.src = w.node THEN e.dst ELSE e.src END, w.depth + 1,
--            w.path || CASE WHEN e.src = w.node THEN e.dst ELSE e.src END
--       FROM kg_edge e JOIN walk w ON (e.src = w.node OR e.dst = w.node)
--      WHERE w.depth < :max_depth
--        AND CASE WHEN e.src = w.node THEN e.dst ELSE e.src END <> ALL (w.path)  -- 防环
--   )
--   SELECT * FROM walk LIMIT :limit;
