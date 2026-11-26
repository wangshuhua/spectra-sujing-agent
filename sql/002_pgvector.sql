-- ===========================================================================
-- 002_pgvector.sql —— 向量账兜底（VECTOR_BACKEND=pgvector 时用）
-- ===========================================================================
-- 为什么需要这一张表：Milvus 是首选，但赛题环境/内网审批未必给得到独立向量库。
-- pgvector 让"混合检索"在**同一个 PG 实例**里就能跑通，链路不因缺组件而断（R9）。
--
-- ★ 与 Milvus 侧必须逐字段等价的三件事（core/schema/milvus_collections.py 为准）：
--     dim = 1024 / metric = COSINE / 近邻索引 = HNSW(M=24, efConstruction=200)
--   任何一条不一致，pgvector 与 Milvus 两条路线的召回结果就没法互相验证。
-- ★ 为什么是 1024 而不是 4096（R8）：pgvector 的 vector 索引上限 2000 维，
--   4096 直接建不了索引；且换维度 = 重建全量索引，代价是整库重灌。
--
-- 相似度算子对照（**用错算子＝度量口径变了，分数完全不可比**）：
--   <=>  cosine distance   ← 本项目用这个（1 - 相似度）
--   <->  L2 distance
--   <#>  negative inner product
-- ===========================================================================

CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS element_vector (
    collection varchar(64)  NOT NULL,               -- sj_dino_element | sj_clip_element | sj_logo_reg
    pk         varchar(64)  NOT NULL,               -- element_id 或 logo_id
    emb        vector(1024) NOT NULL,               -- ★ 维度锁 1024（R8）
    meta       jsonb        NOT NULL DEFAULT '{}'::jsonb,  -- 标量过滤字段的等价物
    model_ver  varchar(64)  NOT NULL DEFAULT '',    -- 换模型后新旧向量不可混查
    created_at timestamp   NOT NULL DEFAULT now(),
    PRIMARY KEY (collection, pk)
);

-- HNSW：与 Milvus 同一套参数（ops 用 vector_cosine_ops 才是 COSINE）
CREATE INDEX IF NOT EXISTS ix_element_vector_hnsw
    ON element_vector USING hnsw (emb vector_cosine_ops)
    WITH (m = 24, ef_construction = 200);

-- 按 collection 分区裁剪：三个库共用一表，查询必须先卡 collection
CREATE INDEX IF NOT EXISTS ix_element_vector_coll ON element_vector (collection);

-- meta 里的标量过滤（category / is_copyright_stock / crop_ratio）走 GIN
CREATE INDEX IF NOT EXISTS ix_element_vector_meta ON element_vector USING GIN (meta);

COMMENT ON TABLE element_vector IS '向量兜底库；与 Milvus 三 collection 语义等价，切换只改 VECTOR_BACKEND';
COMMENT ON COLUMN element_vector.emb IS '1024d 归一化向量；度量 COSINE（<=> ），不是 L2';
COMMENT ON COLUMN element_vector.model_ver IS '来自 model_ver 表；不同版本的向量禁止混在同一 collection 查询';

-- ---------------------------------------------------------------------------
-- 查询模板（core/storage/milvus_client.py::_pgvector_search 用的就是这条）
-- ---------------------------------------------------------------------------
--   SET hnsw.ef_search = 64;                      -- 与 Milvus 的 search ef=64 对齐
--   SELECT pk, 1 - (emb <=> CAST(:q AS vector)) AS score, meta
--     FROM element_vector
--    WHERE collection = :c
--      AND (:expr IS NULL OR meta @> CAST(:expr AS jsonb))   -- 标量过滤等价物
--    ORDER BY emb <=> CAST(:q AS vector)
--    LIMIT :k;
--
-- 灌库前的一次性核对（确认线上维度真的是 1024，防"改了代码没改库"）：
--   SELECT collection, count(*), min(vector_dims(emb)), max(vector_dims(emb))
--     FROM element_vector GROUP BY collection;
