# 素镜 SPECTRA · 素材溯源与版权风险智能体

`spectra_sujing_agent` —— 广告素材**细粒度元素分解 → 图谱化存储 → 混合检索取证 → 三级风险定级**的服务端骨架。

**当前状态：工程骨架 + 全链路可跑通（零外部依赖）**

- 依赖已装（清华镜像源）、代码已实现、SQL 与脚本齐备；
- **多模态模型全部为伪代码 stub**（不下载权重），但接口形状/维度契约真实生效；
- 不接 PG/Milvus/MinIO/OpenSPG/Neo4j/Redis/LLM 网关也能端到端出结果与 CSV 三件套；
- **本轮目标不含"服务上线"**，含"层间契约、数据流、护栏、导出格式是对的"。

> **公开版说明**：本仓库是**可运行的工程骨架** —— 8 个多模态模型是接口一致的伪代码替身
> （形状/维度契约可信，数值不可信），外部中间件全部有 mock 降级，因此 clone 下来
> 零依赖即可跑通端到端。接真模型与现网的前提见「已知限制」与 `docs/风险登记.md`。

## 快速开始（3 条命令）

```bash
cd /Users/wangshuhua/PycharmProjects/spectra_sujing_agent
uv pip install --python .venv/bin/python \
  --index-url https://pypi.tuna.tsinghua.edu.cn/simple/ -r requirements.txt   # ① 依赖
cp .env.example .env                                                          # ② 配置（dev=全 mock）
.venv/bin/python scripts/01_make_demo_zip.py && \
.venv/bin/python scripts/04_seed_pool.py && \
.venv/bin/python scripts/02_smoke_end_to_end.py                               # ③ 端到端冒烟
```

自检与回归：

```bash
.venv/bin/python scripts/03_check_models.py     # 模型层：维度契约 + 输出形状 M1–M11
GRAPH_BACKEND=pg .venv/bin/python scripts/05_check_pg_graph.py
                                                # 关系账兜底路线 P1–P7（写入→"重启"→仍读得到）
.venv/bin/python -m pytest -q                   # 77 条：契约/检索算式/Agent 护栏/图谱(含 pg 后端)/RL+API
```

起服务（可选，本轮不要求）：

```bash
.venv/bin/uvicorn main:app --host 0.0.0.0 --port 8020
curl -s localhost:8020/spectra-sujing-agent/healthz | python3 -m json.tool   # 注意 root_path
```

`/healthz` 会**如实**回三件事：哪些依赖是真连的（`mock_mode`）、各网关实际后端（`backends`）、
模型是不是伪代码（`models.stub`）。`degraded=true` 不是故障，是"骨架已通、等接现网"的诚实标注。

## 模块 ↔ 技术方案章节对照

| 目录 | 方案章节 | 职责 | 关键约束（有测试/断言背书） |
|---|---|---|---|
| `core/contracts.py` | §8 | 层间契约：只有 `ElementLayer` 与 `Evidence` 两类跨层对象 | 任一层可单独替换/降级；`CSV_COLUMNS` 为 ClassVar |
| `config.py` | §2 §9 | 全部配置与选型常量 | 维度锁 1024；`resolve_engine()` 未配置即不启用 |
| `app/pipeline.py` | §8 | 端到端编排：ZIP→分解→向量→检索→图谱→定级→导出 | 幂等键 `sha256+model_ver`，失败只重跑该元素 |
| `app/decompose/` | §3.1 §8-L2 | 四路分解（文本/OCR/人体/logo）→ 五类元素 | 几何只信专家模型（R7）；类别闭集 |
| `app/embed/` | §5.2 §5.5 | 双塔入库 + 词账登记 + 种子池 | 三 collection 同 1024/COSINE（R8） |
| `app/retrieval/` | §6 | 双路召回→RRF(k=60)→LoFTR 几何校验→域名归类→融合打分 | `final=sim×geo+meta+watermark`；灰色带 0.70–0.90 |
| `app/graph/` | §5.3 | 四节点六边回写 + 四条推理 + PG 边表兜底 | 图像字节不进图；中文边名硬拒（R4） |
| `app/agent/` | §4 | 六工具 + LangGraph/Hermes 三级运行时 + trace | ≤3 轮 / ≤15s / 超时转人工 / 全留痕 |
| `app/rl/` | §7 | **Bandit 预算门控 + 分桶阈值 + review 回流**（不是训模型） | 阈值有界、分类别互不污染 |
| `app/risk/` | §6末 §8-L4/L5 | 三级判定 + 素材级组合推理 + CSV 三件套 | 素材级硬规则；免责常驻（R2） |
| `core/models/stub_*.py` | §3 | 8 个多模态能力的**伪代码**替身 | 签名与真模型一致；`scripts/03` 是接入门禁 |
| `core/storage/` | §5 §9 | MinIO/Milvus/OpenSPG/Neo4j/词账/LLM 网关/MinerU 适配 | 每个网关都有 `status()`，无后端时优雅降级 |
| `api/` | §9 | 45 条路由，统一外壳 `{isSuccess,data,errorMessage}` | 失败必须显式 false + `stage`；404/405 同外壳 |
| `sql/` | §5.4 | 事实账 8 表 + pgvector + 图谱边表 | `evidence` 每列可落 CSV 某一列 |
| `scripts/` | §10 | 01 造样本 ZIP / 02 端到端冒烟 / 03 模型自检 / 04 种子池 / 05 PG 图库 / 06 Hermes 真节点冒烟 | C1–C9、M1–M11 全是硬断言 |
| `docs/` | §9 §10 §11 | 部署形态 / OpenSPG 建模 / Neo4j 权限 / 分阶段 / 风险登记 | 现网实测值与待确认事项都在里面 |

规格书原文（需求与验收同源）：`/Users/wangshuhua/Downloads/output/视频制作/00_需求与验收/`
（`技术实现方案_选型与集成设计.md` 401 行 + `技术方案与功能点详细说明.md`）

## 目录结构

```
spectra_sujing_agent/
├── main.py                FastAPI 入口（root_path=/spectra-sujing-agent，45 路由）
├── config.py              配置与选型常量（维度/索引/阈值/引擎解析）
├── database.py model.py   事实账：SQLAlchemy 引擎 + 8 表 ORM
├── core/
│   ├── contracts.py       ★ 层间契约唯一来源
│   ├── models/            8 个多模态 stub（伪代码）+ registry 版本注册
│   ├── schema/            Milvus collection / 图 schema（四节点六边）
│   └── storage/           MinIO·Milvus·OpenSPG·Neo4j·词账·LLM·MinerU 网关
├── app/
│   ├── pipeline.py        端到端编排
│   ├── decompose/ embed/ retrieval/ graph/ agent/ rl/ risk/ queue/
├── api/                   batch decompose retrieval graph risk review agent mineru health
├── sql/  scripts/  test/  docs/
└── .env.example  .env.qas  .env.prd  requirements*.txt  pyproject.toml
```

## 三条不可妥协的纪律

1. **向量维度锁 1024 / COSINE**（HNSW `M=24 efConstruction=200 ef=64`）。
   `assert_dim_contract()` 启动即校验；`upsert()` 维度不符直接拒写。换 embedding 必须全量重刷
   —— `model_ver`（含 `is_stub`）就是为了 A/B 与灰度回滚有据可依（R8）。
2. **图像字节永不进图**。图里只有 `object_key`(→MinIO) 与 `vector_ref`(→Milvus)；
   边名一律 ASCII，未登记关系名 `upsert_edge` 硬拒；溯源四字段写入时登记，禁止事后 Cypher 手补（R4）。
3. **"没查到" ≠ "查失败"**。`api/envelope.py` 强制失败回 `isSuccess=false` + `stage`；
   证据文本必带"不构成法律意见"，且冒烟 C9 是**逐条**校验而非抽检（R2）。

Agent 侧另有护栏契约：**≤3 轮 / 单张 ≤15s / 六工具闭集 / 全程 `agent_trace` 留痕 /
超时或预算耗尽转人工，不硬撑出结论**。三级运行时：默认 `langgraph` →
配了 `HERMES_API_BASE` 才走 `hermes` → 显式禁用则转人工（**不默认指向任何节点**，R2）。

Hermes 客户端**双形态自适应**（`HERMES_MODE=gateway|session|auto`）：
`gateway` = OpenAI 兼容网关（`POST /v1/chat/completions` + Bearer，`model` 填 profile；
`auto` 用 `/health` 的 `platform` 字段探测）；`session` = 三段式 WebUI BFF
（`session/new → chat/start → chat/stream` + cookie）。两形态对上同一套
`submit_task/query_task/is_finished/wait_task` 契约，编排层零改动。
`HERMES_PROFILE` 必须取自 `GET /v1/models`，凭猜填会被上游 403。
真节点冒烟：`HERMES_LIVE_KEY=... .venv/bin/python scripts/06_smoke_hermes_live.py`。

## 已知限制（诚实清单，非 bug）

| 限制 | 影响 | 收口方式 |
|---|---|---|
| 8 个模型是伪代码 | 相似度/分解框**数值不可信**，只有形状与链路可信 | `MODELS_STUB=false` + 替换 `core/models/stub_*.py`，先过 `scripts/03` |
| `_PROGRESS`/`_TASKS`/`_EXPORT_KEYS` 在进程内 | 重启丢进度与产物登记 | 接 Redis/`build_queue` + 对账；接口在无登记时明说"可能已重启"，不猜 key |
| `GRAPH_BACKEND=mock`（默认）为进程内存图 | 重启后子图为空 | 生产走 OpenSPG/Neo4j；轻量路线 `GRAPH_BACKEND=pg` 已接线（`kg_node`+`kg_edge`，需先执行 `sql/003_kg_edge.sql`），重启不丢图 |
| mock 向量库为 numpy 暴力点积 | 不能当性能依据 | 接 Milvus（现网 2.5.10，需鉴权 + 独占 database） |
| 种子池只有合成商标图 | 检索覆盖率不可外推（R1） | `scripts/04 --count 5000` 换真实样图（G1，商务/数据） |
| 所有耗时为设计目标值 | 对外不得称实测（R10） | P7 压测后替换 |
| 无 canvas 前端 | "人工框选修正"只有后端接口 | P0 前端（G3） |

## 接现网时要先看三件事

1. `docs/Neo4j权限.md` —— 应用账号**不要用** `neo4j` 超级账号；API 侧默认只读。
2. `docs/部署形态.md` §4 / §4.5 / §4.6 —— 现网实测水位表（Milvus 需鉴权、MinerU 只有 `/v1/parse/jobs`、图库反查 403）、镜像与权重拉取通道、Hermes 部署形态与 4 个坑。
3. `docs/风险登记.md` —— R1–R10 每条都标了"代码里哪一行在防它"和"还剩什么必须人来关"。

## 与参考工程的关系

结构照 `secai_hr_manager_agent`（`configure_logging → FastAPI(root_path) → CORS → include_router
→ startup → uvicorn`，统一响应外壳、`NoFilterSession`、上下文过滤事件、Hermes/qwenpaw 式
任务客户端 `submit_task/query_task/is_finished/wait_task` 签名一致）。

刻意偏离现网的三处（`resolve_engine` 不静默硬指 99、数据库级权限替代属性过滤隔离、
schema 写前核对替代 Cypher 补写）与理由，见 `docs/风险登记.md` 末节。
