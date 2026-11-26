-- ===========================================================================
-- 001_init.sql —— 事实账（五账中的 PG 部分）
-- ===========================================================================
-- 与 model.py 的 ORM 一一对应。为什么要手写 DDL 而不只靠 create_all：
--   1) 生产建表由 DBA 走工单，需要能逐条 review 的 SQL；
--   2) 分区/扩展/tsvector 生成列/GIN 索引这些 SQLAlchemy 表达不了；
--   3) create_all 只用于本地 SQLite 冒烟，生产以本文件为准。
-- 幂等：全部 IF NOT EXISTS，可反复执行。
-- 目标库：PostgreSQL 14+（jsonb / 生成列 / tsvector 都够用）
-- ===========================================================================

SET search_path TO public;

-- ---------------------------------------------------------------- L1 批次账
CREATE TABLE IF NOT EXISTS batch (
    batch_id     varchar(64)  PRIMARY KEY,
    name         varchar(256) NOT NULL DEFAULT '',
    zip_key      varchar(512) NOT NULL DEFAULT '',        -- 原包在 MinIO 的 object_key
    uploaded_at  timestamp    NOT NULL DEFAULT now(),
    sla_deadline timestamp,                                -- 50 张 ≤3min 的到期时刻
    asset_total  integer      NOT NULL DEFAULT 0,
    state        varchar(32)  NOT NULL DEFAULT 'queued',   -- queued|running|done|partial
    app_id       varchar(64)  NOT NULL DEFAULT '',
    module_id    varchar(64)  NOT NULL DEFAULT '',
    update_time  timestamp    NOT NULL DEFAULT now(),
    update_by    varchar(64)  NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS ix_batch_app_id      ON batch (app_id);
CREATE INDEX IF NOT EXISTS ix_batch_uploaded_at ON batch (uploaded_at DESC);

-- ---------------------------------------------------------------- 素材账
CREATE TABLE IF NOT EXISTS asset (
    asset_id   varchar(64)  PRIMARY KEY,
    batch_id   varchar(64)  NOT NULL,
    filename   varchar(512) NOT NULL DEFAULT '',
    sha256     char(64)     NOT NULL DEFAULT '',           -- 内容寻址：幂等与去重的唯一依据
    object_key varchar(512) NOT NULL DEFAULT '',           -- 原图只在 MinIO，DB 不存字节
    width      integer      NOT NULL DEFAULT 0,
    height     integer      NOT NULL DEFAULT 0,
    exif       jsonb        NOT NULL DEFAULT '{}'::jsonb,  -- EXIF/stock-id → 词账
    risk_level varchar(16)  NOT NULL DEFAULT '',           -- high|mid|low|manual
    created_at timestamp    NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS ix_asset_batch_id ON asset (batch_id);
CREATE INDEX IF NOT EXISTS ix_asset_sha256   ON asset (sha256);   -- 跨批次同图命中

-- ---------------------------------------------------------------- 元素账
CREATE TABLE IF NOT EXISTS element (
    element_id        varchar(64)  PRIMARY KEY,
    asset_id          varchar(64)  NOT NULL,
    batch_id          varchar(64)  NOT NULL DEFAULT '',
    category          varchar(32)  NOT NULL,               -- 背景图|人物|商品|标识|水印文字
    bbox              jsonb        NOT NULL DEFAULT '{}'::jsonb,  -- {x,y,w,h} 原图像素
    mask_key          varchar(512) NOT NULL DEFAULT '',    -- → MinIO
    rgba_key          varchar(512) NOT NULL DEFAULT '',    -- → MinIO
    source_path       varchar(16)  NOT NULL DEFAULT 'text',-- text|ocr|body|logo
    conf              double precision NOT NULL DEFAULT 0,
    crop_ratio        double precision NOT NULL DEFAULT 0, -- 兼作 Milvus 标量过滤字段
    brand             varchar(128) NOT NULL DEFAULT '',
    source_domain     varchar(128) NOT NULL DEFAULT '',
    is_copyright_stock boolean     NOT NULL DEFAULT false,
    license_status    varchar(32)  NOT NULL DEFAULT 'unknown',
    dino_fingerprint  varchar(64)  NOT NULL DEFAULT '',    -- 向量指纹（不是向量本身）
    clip_fingerprint  varchar(64)  NOT NULL DEFAULT '',
    is_manual_fixed   boolean      NOT NULL DEFAULT false, -- 人工修正过的元素，重跑不得静默覆盖
    reviewer          varchar(64)  NOT NULL DEFAULT '',
    fixed_at          timestamp,
    created_at        timestamp    NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS ix_element_asset_id  ON element (asset_id);
CREATE INDEX IF NOT EXISTS ix_element_batch_id  ON element (batch_id);
CREATE INDEX IF NOT EXISTS ix_element_category  ON element (category);
CREATE INDEX IF NOT EXISTS ix_element_fp_dino   ON element (dino_fingerprint);
CREATE INDEX IF NOT EXISTS ix_element_fp_clip   ON element (clip_fingerprint);

-- ---------------------------------------------------------------- 证据账
CREATE TABLE IF NOT EXISTS evidence (
    evidence_id       varchar(64)  PRIMARY KEY,
    element_id        varchar(64)  NOT NULL,
    source_url        varchar(1024) NOT NULL DEFAULT '',
    domain            varchar(256) NOT NULL DEFAULT '',
    domain_type       varchar(32)  NOT NULL DEFAULT 'other',  -- copyright_stock|social|news|other
    sim_global        double precision NOT NULL DEFAULT 0,    -- RRF 融合后归一相似度
    geo_inlier_ratio  double precision NOT NULL DEFAULT 0,    -- LoFTR 几何一致率
    feat_matches      integer      NOT NULL DEFAULT 0,        -- 特征点匹配对数（举证用）
    watermark_hit     varchar(256) NOT NULL DEFAULT '',       -- 水印编号命中
    exif_hit          varchar(256) NOT NULL DEFAULT '',       -- EXIF stock-id 命中
    final_score       double precision NOT NULL DEFAULT 0,    -- = sim×geo + 元数据 + 水印加分
    risk_level        varchar(16)  NOT NULL DEFAULT 'low',
    rationale         text         NOT NULL DEFAULT '',       -- 给法务读（必带"不构成法律意见"）
    trace             jsonb        NOT NULL DEFAULT '{}'::jsonb, -- Agent 工具序列回放
    created_at        timestamp    NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS ix_evidence_element_id ON evidence (element_id);
CREATE INDEX IF NOT EXISTS ix_evidence_score      ON evidence (final_score DESC);
CREATE INDEX IF NOT EXISTS ix_evidence_created_at ON evidence (created_at DESC);
-- 复核台按"高风险优先"取队列，这条是热查询
CREATE INDEX IF NOT EXISTS ix_evidence_risk_score ON evidence (risk_level, final_score DESC);

-- ---------------------------------------------------------------- 复核账（RL 唯一奖励源）
CREATE TABLE IF NOT EXISTS review (
    review_id  varchar(64) PRIMARY KEY,
    element_id varchar(64) NOT NULL,
    category   varchar(32) NOT NULL DEFAULT '',        -- RL 分桶键（必须是元素类别）
    action     varchar(32) NOT NULL,                   -- confirm|false_positive|missed
    reviewer   varchar(64) NOT NULL DEFAULT '',
    at         timestamp   NOT NULL DEFAULT now(),
    note       text        NOT NULL DEFAULT '',
    CONSTRAINT ck_review_action CHECK (action IN ('confirm','false_positive','missed'))
);
CREATE INDEX IF NOT EXISTS ix_review_element_id ON review (element_id);
CREATE INDEX IF NOT EXISTS ix_review_cat_at     ON review (category, at DESC);

-- ---------------------------------------------------------------- 模型版本账
CREATE TABLE IF NOT EXISTS model_ver (
    registry_key    varchar(64) PRIMARY KEY,          -- detector|embed_dino|embed_clip|embed_text|matcher…
    model_id        varchar(128) NOT NULL,
    dim             integer      NOT NULL DEFAULT 0,
    metric          varchar(16)  NOT NULL DEFAULT '',
    version         varchar(64)  NOT NULL,
    is_stub         boolean      NOT NULL DEFAULT true,     -- true=伪代码实现（未加载权重）
    is_active       boolean      NOT NULL DEFAULT true,
    registered_at   timestamp    NOT NULL DEFAULT now()
);
COMMENT ON TABLE model_ver IS '向量必须带 model_ver：换模型后新旧向量不可混查（防"串味"）';

-- ---------------------------------------------------------------- Agent 过程留痕
CREATE TABLE IF NOT EXISTS agent_trace (
    trace_id   varchar(64) PRIMARY KEY,
    run_id     varchar(64) NOT NULL DEFAULT '',
    element_id varchar(64) NOT NULL,
    round      integer     NOT NULL DEFAULT 1,        -- 护栏：≤3 轮
    tool       varchar(64) NOT NULL,                  -- 六工具闭集之一
    input      jsonb       NOT NULL DEFAULT '{}'::jsonb,
    observed   jsonb       NOT NULL DEFAULT '{}'::jsonb,
    judgement  text        NOT NULL DEFAULT '',
    cost_ms    integer     NOT NULL DEFAULT 0,
    engine     varchar(16) NOT NULL DEFAULT 'langgraph',
    created_at timestamp   NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS ix_trace_element_id ON agent_trace (element_id, created_at);
CREATE INDEX IF NOT EXISTS ix_trace_run_id     ON agent_trace (run_id);

-- ---------------------------------------------------------------- 并发抢占队列
CREATE TABLE IF NOT EXISTS build_queue (
    task_id     varchar(64) PRIMARY KEY,
    batch_id    varchar(64) NOT NULL DEFAULT '',
    asset_id    varchar(64) NOT NULL DEFAULT '',
    stage       varchar(32) NOT NULL DEFAULT 'decompose', -- decompose|embed|search|graph
    state       varchar(16) NOT NULL DEFAULT 'queued',    -- queued|submitting|done|unknown
    worker      varchar(128) NOT NULL DEFAULT '',
    lease_until timestamp,
    attempts    integer     NOT NULL DEFAULT 0,
    error       text        NOT NULL DEFAULT '',
    update_time timestamp   NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS ix_queue_state ON build_queue (state);
CREATE INDEX IF NOT EXISTS ix_queue_state_lease ON build_queue (state, lease_until);
COMMENT ON COLUMN build_queue.state IS 'submitting 卡住判 unknown 且**不自动重试**（避免重复计费/重复写向量）';

-- ---------------------------------------------------------------- 词账（关键词召回路）
-- 混合检索的第二路：中文分词后的 tsvector + GIN。KEYWORD_BACKEND=es 时本表可留空。
CREATE TABLE IF NOT EXISTS keyword_doc (
    doc_id     varchar(128) PRIMARY KEY,              -- element_id / "domain:xxx" / "brand:xxx"
    body       text         NOT NULL DEFAULT '',
    -- 生成列：写入 body 自动更新，避免应用侧漏更新导致倒排与正文不一致
    tsv        tsvector GENERATED ALWAYS AS (to_tsvector('simple', body)) STORED,
    meta       jsonb        NOT NULL DEFAULT '{}'::jsonb,
    update_time timestamp   NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS ix_keyword_tsv ON keyword_doc USING GIN (tsv);
