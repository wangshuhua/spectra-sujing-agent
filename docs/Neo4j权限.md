# Neo4j 多租户权限（现网根因与素镜侧改进）

## 1. 根因判断：不是图库能力不足，是权限层缺失

现网实测（11-19）：Neo4j 企业版 **5.25.1**，原生 multi-database，**40 个 db 在线、
27 个 `kg*` 库与 project 一一对应** —— 图库侧的隔离粒度是够的。

"项目之间分割不清晰"的真正原因是：**整实例只有 `neo4j` 一个超级账号**，
没有 per-database read-only、没有 RBAC。于是所有人拿**属性过滤**
（`WHERE n.kg_task_id = ...`）当隔离用 —— 这是把溯源标签误用成安全边界：
属性过滤是查询条件，任何能连上的人都可以不写这个 WHERE。

**结论：不换图库。** 换库解决不了"没有只读账号"这件事，
而且要连带丢掉现网 27 个 project 已调通的建库/schema/写入/溯源/统计。

## 2. 素镜侧两条改进要求

### ① 建 per-database read-only 账号
让属性过滤退回它本来的用途（溯源标签 `kg_task_id`/`kg_run_id`），隔离交给数据库级权限。

代码入口：`core/storage/neo4j_client.py::ensure_readonly_account(target_db, user)`
（幂等 `CREATE USER ... IF NOT EXISTS` + `GRANT READ ON DATABASE`；
默认密码 `CHANGE_ME_ro`，**创建后必须立刻改**）。

### ② 溯源字段登记进 schema
杜绝"直连 Cypher 补写"，见 `docs/OpenSPG建模.md` R4-1/R4-3。

## 3. 账号矩阵（建议）

| 账号 | 范围 | 用途 | 关键约束 |
|---|---|---|---|
| `spectra_ro` | `kg_spectra` 单库 **READ** | 复核界面子图查看、四条推理 | 应用侧默认用它；**推理一律只读** |
| `spectra_writer` | `kg_spectra` 单库 READ/WRITE | 仅 `app/graph/writer.py` 服务账号 | 不给 API 层；不给 Agent |
| `neo4j`(admin) | 全实例 | 建库/建账号/授权 | 仅运维使用，不进应用配置 |

```cypher
-- 由 DBA 执行（应用账号不需要 system 权限）
CREATE USER spectra_ro     IF NOT EXISTS SET PASSWORD '<从密管系统取>' CHANGE NOT NULL;
CREATE USER spectra_writer IF NOT EXISTS SET PASSWORD '<从密管系统取>' CHANGE NOT NULL;

CREATE DATABASE kg_spectra IF NOT EXISTS WAIT;

GRANT READ ON DATABASE kg_spectra TO spectra_ro;
GRANT READ, WRITE ON DATABASE kg_spectra TO spectra_writer;

SHOW PRIVILEGES YIELD * WHERE SELECTED_USER IN ['spectra_ro','spectra_writer'];
```

`.env` 侧对应：

```ini
NEO4J_URI=bolt://<graph-host>:7687
NEO4J_DATABASE=kg_spectra          # 一 project 一 db，不与他方共用
NEO4J_USER=spectra_ro              # API 进程用只读账号
NEO4J_PASSWORD=<从密管系统取>
```

**为什么 API 侧默认只读**：本工程图库写入只发生在 `app/graph/writer.py`（确定性服务）。
API 与 Agent 拿只读账号，即使代码写错、即使提示词被注入，
也**改不动取证图谱**。这是比"代码里小心一点"更硬的保证。

## 4. 合规提醒（R3）

Neo4j **Enterprise 按 core 收费**，现网是裸 docker 起的，License 是否已采购**待商务确认**。

若必须规避，两条路线（都不需要改业务代码，只换 `GRAPH_BACKEND`）：

| 路线 | 实现 | 代价 |
|---|---|---|
| PG 边表 + 递归 CTE | `app/graph/pg_edge.py`（`kg_edge(src,type,dst,props,kg_run_id)` + `kg_node(label,node_id,props,kg_run_id)`），由 `GRAPH_BACKEND=pg` 接入 `GraphGateway` 读写 | ≤3 跳；赛题推理只需 2 跳，够用。节点也落库 → 重启不丢子图。多租户用 PG 原生 GRANT/RLS，**顺手把隔离问题也解决了** |
| Apache AGE | 需运维加装扩展 | graph 间 schema 级物理隔离，不额外收费；工期 +2~3d |

> 注意：**Graphify / Semantica 是错配**，不要引入 —— 前者是面向代码理解的 skill 工具
> （无多租户、无落库治理），后者 stars≤3、无 license 或已停更。

## 5. 验收清单（接现网时逐条打勾）

- [ ] `SHOW DATABASES` 能看到 `kg_spectra`，且不与 `kg*` 其他库混用
- [ ] 应用配置里**不是** `neo4j` 超级账号
- [ ] `spectra_ro` 执行 `CREATE (...)` 必须报权限错误（**验证只读确实生效**）
- [ ] 复核界面子图走 `spectra_ro`；写入服务单独用 `spectra_writer`
- [ ] 四条推理在只读账号下全部跑通（说明没有偷偷依赖写操作）
- [ ] 溯源字段可由 `kg_run_id` 反查，且无需任何手工 Cypher
- [ ] Enterprise License 状态有书面结论（R3 关闭条件）
