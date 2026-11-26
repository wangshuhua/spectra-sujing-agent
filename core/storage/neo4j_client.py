"""Neo4j 5.25.1E 直连（只读查询 + 写后核对用；写路径优先走 OpenSPG）。

选型结论沿用 11-19 判断[实测]：**不换图库**。
- 现网 27 个 project 的建库/schema/写入/溯源/统计已调通；
- "分割不清晰"的根因是**权限层缺失**（只有 neo4j 一个账号，无 per-database read-only + RBAC），
  不是 Neo4j 能力不足 —— 企业版 5.25.1 原生 multi-database，实测 40 db 在线、27 个 kg* 库与 project 一一对应；
- Graphify/Semantica 属错配（前者面向代码理解、无多租户；后者 stars≤3/停更）。

★ 两条素镜改进要求落在这里：
  ① `ensure_readonly_account()` 建 per-database read-only 账号，让"属性过滤"退回本来用途；
  ② 溯源字段走 schema（见 openspg_client），**不要用直连 Cypher 补写属性**。
★ R3 合规：Neo4j Enterprise 按 core 收费，现网裸 docker 起，License 需商务确认；
   规避路线见 app/graph/pg_edge.py（PG 边表 + 递归 CTE）与 Apache AGE。
"""
from __future__ import annotations

import logging
from typing import Dict, List, Optional

from config import NEO4J_DATABASE, NEO4J_PASSWORD, NEO4J_URI, NEO4J_USER
from core.schema.graph_schema import REASONING_QUERIES

logger = logging.getLogger(__name__)


class Neo4jGateway:
    def __init__(self) -> None:
        self.enabled = bool(NEO4J_URI and NEO4J_USER)
        self._driver = None
        if self.enabled:
            try:
                from neo4j import GraphDatabase

                self._driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
                self._driver.verify_connectivity()
                logger.info("Neo4j 已连接：%s db=%s", NEO4J_URI, NEO4J_DATABASE)
            except Exception as exc:
                logger.warning("Neo4j 连接失败(%s) → 只读查询降级（图谱推理走 Python 实现）", exc)
                self.enabled = False
                self._driver = None

    def run_read(self, cypher: str, **params) -> List[dict]:
        if not self._driver:
            return []
        try:
            with self._driver.session(database=NEO4J_DATABASE) as sess:
                return [dict(r) for r in sess.run(cypher, **params)]
        except Exception as exc:
            logger.warning("Neo4j 查询失败：%s", exc)
            return []

    def reasoning(self, name: str, **params) -> List[dict]:
        """四条可演示推理之一（图谱唯一价值 = 复用）。"""
        cypher = REASONING_QUERIES.get(name)
        if cypher is None:
            raise KeyError(f"未知推理查询 {name}，可选：{list(REASONING_QUERIES)}")
        return self.run_read(cypher, **params)

    def ensure_readonly_account(self, target_db: str = NEO4J_DATABASE, user: str = "spectra_ro") -> Optional[str]:
        """改进要求①：per-database read-only 账号（现网只有 neo4j 单账号 → 属性过滤被误当隔离用）。"""
        if not self._driver:
            logger.info("Neo4j 未连接，跳过只读账号创建（部署时执行 docs/Neo4j权限.md）")
            return None
        pwd = "CHANGE_ME_ro"
        try:
            with self._driver.session(database="system") as sess:
                sess.run("CREATE USER $u IF NOT EXISTS SET PASSWORD $p CHANGE NOT NULL", u=user, p=pwd)
                sess.run(f"GRANT READ ON DATABASE `{target_db}` TO `{user}`")
            logger.info("已创建只读账号 %s（库 %s）—— 请立即改密码", user, target_db)
            return user
        except Exception as exc:
            logger.warning("只读账号创建失败（权限不足？）：%s", exc)
            return None

    def list_databases(self) -> List[str]:
        rows = self.run_read("SHOW DATABASES YIELD name")
        return [r["name"] for r in rows]

    def close(self) -> None:
        if self._driver:
            self._driver.close()

    def status(self) -> Dict[str, object]:
        return {"enabled": self.enabled, "uri": NEO4J_URI, "database": NEO4J_DATABASE}


_gateway: Optional[Neo4jGateway] = None


def neo4j_gateway() -> Neo4jGateway:
    global _gateway
    if _gateway is None:
        _gateway = Neo4jGateway()
    return _gateway
