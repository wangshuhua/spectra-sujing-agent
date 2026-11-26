# OpenSPG 建模与写入纪律（关系账 / R4 规避）

> 一句话原则：**图像字节永不进图**。进图的是元素的"身份"和"关系"，
> 像素在 MinIO、向量在 Milvus，图里只留 `object_key` 与 `vector_ref` 两个引用。

## 1. schema 单一来源

全部定义在 `core/schema/graph_schema.py`，代码里没有第二份：

| 内容 | 常量 | 被谁消费 |
|---|---|---|
| 节点属性 | `NODE_TYPES` | `alter_schema()` 登记 / `_check_props()` 写前核对 |
| 边定义 | `EDGE_TYPES`（含 `cn` 显示名、`src`/`dst` 端点类型） | 同上 + `/graph/schema` |
| 取证主图四节点 | `PROVENANCE_NODE_TYPES` | `/graph/schema.primary_nodes` + 测试 |
| 溯源四字段 | `config.KG_PROVENANCE_FIELDS` | 节点属性登记 + 边属性登记 |
| 兜底边表 | `PG_EDGE_TABLE_DDL`（与 `sql/003_kg_edge.sql` 同内容） | `app/graph/pg_edge.py` |
| 四条推理 | `REASONING_QUERIES` | `app/graph/reasoning.py` / `/graph/reasoning` |

## 2. 节点与边

**取证主图四节点**：`Element` · `Source` · `License` · `Judgment`
（`Material` 是 `REUSED_IN` 边的终点，属"同源复用"闭环的扩展节点，不在主四节点口径内。）

**六条边（名字一律 ASCII 大写蛇形）**：

| 边名 | 中文显示名 | 起 → 止 | 语义 |
|---|---|---|---|
| `FROM_SOURCE` | 来自 | Element → Source | 元素来自某来源 |
| `RESTRICTED_BY` | 受限于 | Source → License | 来源受某许可约束 |
| `JUDGED_AS` | 判定为 | Element → Judgment | 元素被人工判定为 |
| `SAME_ORIGIN` | 同源 | Element ↔ Element | 跨批次同源（**图谱唯一价值 = 复用**） |
| `REUSED_IN` | 复用于 | Element → Material | 元素被复用于某投放素材 |
| `LICENSE_GAP` | 缺口 | License → License | 许可范围未覆盖投放场景 |

**溯源四字段**（每个节点 + 每条边都带，写入时登记）：
`kg_task_id` / `kg_run_id` / `batch_id` / `created_ts`
（元素自身定位靠 `Element.element_id` 主键 + 边的起终点，不重复登记成共有属性。）

## 3. 现网三条实测坑与代码级规避

### R4-1 未登记属性被静默丢弃
OpenSPG `upsertVertex` 对 schema 未声明的属性**不报错、直接丢**。表现是"写进去了但查不出来"，
排障成本极高，现网因此被逼出"直连 Cypher 补写"的歪路。

规避（`core/storage/openspg_client.py::_check_props`）：写入前对照 `all_registered_props()`，
未登记字段**剔除并打 ERROR 日志**，而不是让下游以为写成功了。

### R4-2 未登记的中文关系名不落库
`upsert_edge("来自", ...)` 在现网是**静默失败**。
`upsert_edge()` 现在对不在 `EDGE_TYPES` 的关系名直接 `raise ValueError`
（含中文与拼错的 ASCII 名），测试 `test_upsert_edge_rejects_chinese_relation_name` 钉住这条。
中文名只存在于 `EDGE_TYPES[*]["cn"]`，用于前端展示。

### R4-3 关系类型难以 alterSchema 追加
所以**首次建库就把溯源字段一次性登记全**（`alter_schema()` 里 relationTypes 的
`properties` 直接给 `provenance_fields()`），不留"先上线后补 schema"的尾巴。

### 写后核对
`OPENSPG_VERIFY_AFTER_WRITE=true` 时，`upsert_node` 之后立刻 `get_node` 回读；
批次跑完按 `kg_run_id` 做一次 count 核对（`app/graph/writer.py`）。
"这条边是哪一次跑出来的"必须能反查 —— 一旦有人手补 Cypher，这个能力就永久失效。

## 4. 写入路径

```
app/graph/writer.py::write_element_graph(layers, results, run_id, batch_id, task_id)
   ├─ Element 节点（object_key→MinIO, vector_ref→Milvus, risk_level, +溯源四字段）
   ├─ Source 节点（source_url 归一化为 source_key；library_id 取 EXIF/水印命中）
   ├─ License 节点（license_type / scope / is_editorial_only / territory）
   ├─ FROM_SOURCE 边（props 带 score=final_score + 溯源）
   ├─ JUDGED_AS 边（仅有人工判定时）
   └─ SAME_ORIGIN 边（跨批次同源：靠 dino/clip 指纹相同或高相似判定）
      ↓ 改判
   write_judgment(element_id, action, reviewer, rationale) → Judgment 节点 + JUDGED_AS 边
```

**边由确定性服务写，不由 Agent 直连。** Agent 只产出决策与留痕（`agent_trace`），
是否落图由 `writer` 判断 —— 否则图谱内容会随模型行为漂移，取证链不可复现。

## 5. 四条可演示推理

`GET /graph/reasoning` 看清单，`POST /graph/reasoning/{name}` 执行；
图库不可达时 `app/graph/reasoning.py` 走 Python 兜底（在 mock 图库上算），
保证"推理能力"在没有 Neo4j 的环境里也演示得出来。

1. **跨批次同源** —— `MATCH (a:Element)-[:SAME_ORIGIN]-(b:Element) WHERE a.batch_id <> b.batch_id`
   （无向匹配：同源边语义上无方向，只查 `out` 会漏掉对侧那条）
2. **许可范围缺口** —— Element→Source→License 再 `OPTIONAL MATCH (l)-[:LICENSE_GAP]->(need)`
3. **水印残留即第三方证据** —— `category='水印文字'` 且 `domain_type='copyright_stock'`
4. **改判回写为判例** —— 取同类目的 `false_positive`/`missed` 判例文字，喂回复核界面

## 6. 轻量替代路线（Neo4j License 未确认时 / R3）

一条配置切换：`GRAPH_BACKEND=pg` → `GraphGateway` 的 `upsert_node / upsert_edge / get_node /
neighbors` 全部转调 `app/graph/pg_edge.py`，落 PG 两张表 + 递归 CTE：

| 表 | 键 | 用途 |
|---|---|---|
| `kg_edge(src, type, dst, props jsonb, kg_run_id)` | `(src,type,dst)` | 六边闭集；ON CONFLICT 覆盖 → 重复跑批次不长重复边 |
| `kg_node(label, node_id, props jsonb, kg_run_id)` | `(label,node_id)` | 节点属性也落库 → **重启后子图不空**（这是它区别于 mock 的唯一实质价值） |

- 语义与 mock 分支逐字对齐：`neighbors` 的 `out/in/any` 严格分向，未知取值直接 `ValueError`
  （静默返回空会被误读成"这个元素没有边"）；对端 `label` 由 `LEFT JOIN kg_node` 带出。
- 表不存在时启动打 **ERROR** 并临时退回内存，`GET /graph/stats` 的 `persistent=false` + `note`
  如实写明"重启即丢"——**不允许出现"文档说能用、实际静默退化"**。
- ≤3 跳够用（赛题推理只需 2 跳）；
- 顺手解决现网"分割不清晰"的根因：**PG 的 GRANT/RLS 是现成的多租户隔离**，
  比"拿属性过滤当隔离"更正；
- 推荐替代 = **Apache AGE**（graph 间 schema 级物理隔离 + PG 原生权限，不额外收费）。

## 7. 建库操作顺序（新环境）

```bash
.venv/bin/python -m pytest -q                      # 先确认 schema 自洽（测试会读 NODE_TYPES）
psql -f sql/001_init.sql                           # 事实账（8 表）
psql -f sql/002_pgvector.sql                       # 向量兜底（可选）
psql -f sql/003_kg_edge.sql                        # 边表兜底（GRAPH_BACKEND=pg 时必须）
.venv/bin/python -c "from core.storage import graph_gateway as g; print(g().ensure_schema())"
.venv/bin/python scripts/04_seed_pool.py --count 5000
.venv/bin/python scripts/02_smoke_end_to_end.py    # 端到端跑一遍并按 kg_run_id 核对
```
