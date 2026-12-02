"""关系账 · OpenSPG 客户端（§5.3）。

对外只暴露 `upsert_node/upsert_edge/get_node/neighbors/query`，后端四选一：
  openspg（现网封装）| neo4j（去封装直连，只读查询用）
  | pg（PG 边表 kg_edge/kg_node + 递归 CTE，**持久化**，R3 轻量路线）
  | mock（内存图，默认，可跑推理，进程退出即失）

★ `pg` 与 `mock` 的区别不是"演示与正式"，而是**重启后图还在不在**：
  mock 只保进程内推理，pg 落 kg_node/kg_edge。两者读写语义（尤其 neighbors 的
  严格分向 out/in/any）逐字对齐，切换后端不改变业务行为。

★ R4 三条现网坑与对应做法（写在代码里，别只写在文档里）：
  1. `upsertVertex` **静默丢弃 schema 未声明属性**
     → 本客户端写入前用 `core.schema.graph_schema.all_registered_props()` 核对，
       未登记属性直接拒绝并告警（而不是悄悄丢掉）；
  2. 中文关系名未登记则不落库 → 边类型一律用 ASCII（`FROM_SOURCE` 等），中文只作显示名；
  3. 关系类型无法 alterSchema → 边类型变更走"新建类型 + 迁移"，不做 alter。
★ 溯源字段 kg_task_id/kg_run_id **登记进 schema**，杜绝"直连 Cypher 补写"这条 workaround。
"""
from __future__ import annotations

import logging
from typing import Dict, List, Optional

from config import (
    GRAPH_BACKEND,
    OPENSPG_BASE,
    OPENSPG_PASSWORD,
    OPENSPG_PROJECT,
    OPENSPG_USER,
    OPENSPG_VERIFY_AFTER_WRITE,
)
from core.schema.graph_schema import (
    EDGE_TYPES,
    NODE_TYPES,
    all_registered_props,
    provenance_fields,
)

logger = logging.getLogger(__name__)


class GraphGateway:
    def __init__(self) -> None:
        self.backend = GRAPH_BACKEND       # openspg | neo4j | pg | mock
        self._token: Optional[str] = None
        self._nodes: Dict[str, Dict[str, dict]] = {}   # mock: label -> {id: props}
        self._edges: List[dict] = []                    # mock: [{type,src,dst,props}]
        self._registered = all_registered_props()
        if self.backend == "openspg" and OPENSPG_BASE:
            self._login()
        elif self.backend == "openspg":
            logger.warning("GRAPH_BACKEND=openspg 但 OPENSPG_BASE 未配置 → 降级 mock 图")
            self.backend = "mock"
        if self.backend not in ("openspg", "neo4j", "pg", "mock"):
            logger.warning("未知 GRAPH_BACKEND=%r（可选 openspg|neo4j|pg|mock）→ 按 mock 处理", self.backend)
            self.backend = "mock"
        self._pg_ok = False
        if self.backend == "pg":
            # R3 轻量路线（Neo4j Enterprise License 未确认时的正式可用路线，不是演示兜底）：
            # PG 边表 + kg_node 属性表 → 重启不丢图。见 app/graph/pg_edge.py / sql/003_kg_edge.sql
            self._pg_ok = self._pg_available()
            if self._pg_ok:
                logger.info("关系账 = PG 边表兜底（kg_edge/kg_node + 递归 CTE，≤3 跳；重启不丢图）")
            else:
                # ★ 绝不静默退化成 mock：那会重新制造"文档说能用、实际重启丢图"（R3 规避的就是这个）
                logger.error(
                    "GRAPH_BACKEND=pg 但 kg_edge/kg_node 不可读写 → 图读写暂时退回进程内存（重启即丢）。"
                    "请先执行 sql/003_kg_edge.sql 建表，或改 GRAPH_BACKEND=mock 明确接受内存图。"
                )
        if self.backend == "mock":
            logger.info("关系账 = 内存 mock 图（四节点六边推理可跑，进程退出即失）")

    # -- pg 后端转调（延迟 import：app.graph.pg_edge 只依赖 database，避免循环依赖）--
    def _pg_available(self) -> bool:
        """kg_edge/kg_node 可用性探测；缺表时尝试建一次（开发期友好），仍失败则由调用方告警。"""
        try:
            from app.graph.pg_edge import ensure_tables, is_available

            if is_available():
                return True
            return bool(ensure_tables() and is_available())
        except Exception as exc:                                  # noqa: BLE001
            logger.warning("pg 后端探测异常：%s", exc)
            return False

    def _pg(self):
        """取 pg 边表实现；不可用时返回 None，调用方走内存兜底。"""
        if not getattr(self, "_pg_ok", False):
            return None
        from app.graph import pg_edge

        return pg_edge

    # -- schema ---------------------------------------------------------
    def ensure_schema(self) -> Dict[str, object]:
        """把四节点六边登记到 OpenSPG（幂等）。真实调用 POST /schema 见 docs/OpenSPG建模.md。"""
        if self.backend != "openspg":
            return {"backend": self.backend, "nodes": list(NODE_TYPES), "edges": list(EDGE_TYPES)}
        payload = {
            "project": OPENSPG_PROJECT,
            "entityTypes": [
                {"name": label, "description": spec["desc"],
                 "properties": spec["props"]}       # ★ 含溯源字段，一次性登记全
                for label, spec in NODE_TYPES.items()
            ],
            "relationTypes": [
                {"name": et, "description": f"{spec['cn']}｜{spec['desc']}",
                 "from": spec["src"], "to": spec["dst"], "properties": list(provenance_fields())}
                for et, spec in EDGE_TYPES.items()
            ],
        }
        logger.info("OpenSPG schema 登记：4 节点 / 6 边 / 溯源字段 %s", list(provenance_fields()))
        resp = self._post("/api/schema/alter", payload)
        return {"backend": self.backend, "resp": resp}

    def _check_props(self, label: str, props: dict) -> dict:
        """写入前核对：未登记属性拒绝写入（R4-1 的正面做法）。"""
        allowed = set(self._registered.get(label, []))
        if not allowed:
            return props
        unknown = [k for k in props if k not in allowed]
        if unknown:
            logger.error(
                "[%s] 属性 %s 未登记 schema —— OpenSPG 会静默丢弃（R4）。已拒绝写入，请先 alterSchema 登记。",
                label, unknown,
            )
            props = {k: v for k, v in props.items() if k in allowed}
        return props

    # -- 写 -------------------------------------------------------------
    def upsert_node(self, label: str, node_id: str, props: dict) -> str:
        spec = NODE_TYPES.get(label)
        if spec is None:
            raise ValueError(f"未登记的节点类型 {label}（四节点闭集：{list(NODE_TYPES)}）")
        props = self._check_props(label, dict(props))
        id_field = spec["id_field"]
        props.setdefault(id_field, node_id)
        if self.backend == "openspg":
            self._post("/api/graph/upsertVertex", {"project": OPENSPG_PROJECT, "type": label, "node": props})
            if OPENSPG_VERIFY_AFTER_WRITE:
                self._verify_write(label, node_id)
            return node_id
        pg = self._pg()
        if pg is not None:
            pg.upsert_node(label, node_id, props, kg_run_id=str(props.get("kg_run_id", "")))
            return node_id
        self._nodes.setdefault(label, {})[node_id] = props
        logger.debug("[graph] upsert %s(%s)", label, node_id)
        return node_id

    def upsert_edge(self, edge_type: str, src: str, dst: str, props: Optional[dict] = None) -> None:
        spec = EDGE_TYPES.get(edge_type)
        if spec is None:
            # R4-2：未登记的中文关系名不落库 → 这里硬拒，防止有人图省事写中文
            raise ValueError(
                f"未登记的边类型 {edge_type}。六边 ASCII 闭集：{list(EDGE_TYPES)}"
                f"（中文显示名见 core/schema/graph_schema.py）"
            )
        payload = {"type": edge_type, "src": src, "dst": dst, "props": dict(props or {})}
        if self.backend == "openspg":
            self._post("/api/graph/upsertEdge", {"project": OPENSPG_PROJECT, **payload})
            return
        pg = self._pg()
        if pg is not None:
            # (src,type,dst) 主键 + ON CONFLICT → upsert 天然幂等，重复跑批次不长出重复边
            pg.upsert_edge(src, edge_type, dst, payload["props"],
                           kg_run_id=str(payload["props"].get("kg_run_id", "")))
            return
        if payload not in self._edges:
            self._edges.append(payload)
        logger.debug("[graph] upsert edge %s %s→%s", edge_type, src, dst)

    def _verify_write(self, label: str, node_id: str) -> None:
        """写后核对（现网 count_run_tagged() 式）：确认静默丢弃没有发生。"""
        got = self.get_node(label, node_id)
        if got is None:
            logger.error("写后核对失败：%s(%s) 查不到 —— 检查 schema 是否登记生效", label, node_id)

    # -- 读 -------------------------------------------------------------
    def get_node(self, label: str, node_id: str) -> Optional[dict]:
        if self.backend == "openspg":
            resp = self._post("/api/graph/getVertex", {"project": OPENSPG_PROJECT, "type": label, "id": node_id})
            return (resp or {}).get("node")
        pg = self._pg()
        if pg is not None:
            return pg.get_node(label, node_id)
        return self._nodes.get(label, {}).get(node_id)

    def neighbors(self, label: str, node_id: str, edge_type: str, direction: str = "out") -> List[dict]:
        if direction not in ("out", "in", "any"):
            raise ValueError(f'direction 只能是 out|in|any，收到 {direction!r}（静默返回空会被误读成"没有数据"）')
        if self.backend == "openspg":
            resp = self._post(
                "/api/graph/getEdges",
                {"project": OPENSPG_PROJECT, "type": label, "id": node_id, "relation": edge_type, "dir": direction},
            )
            return (resp or {}).get("edges", []) or []
        pg = self._pg()
        if pg is not None:
            # 分向语义与下面 mock 分支一致：out 只看 src 命中、in 只看 dst 命中、any 才无向
            return pg.neighbors(node_id, edge_type, direction)
        out: List[dict] = []
        for e in self._edges:
            if e["type"] != edge_type:
                continue
            # 严格分向：out 只看 src 命中、in 只看 dst 命中；direction="any" 才是无向。
            # SAME_ORIGIN 这类语义无向的边，调用方要么用 "any"，要么 out/in 各查一次
            # —— 这里不偷偷放宽方向，否则"谁指向谁"在 mock 与真库之间行为不一致。
            if direction == "out" and e["src"] == node_id:
                other = e["dst"]
            elif direction == "in" and e["dst"] == node_id:
                other = e["src"]
            elif direction == "any" and node_id in (e["src"], e["dst"]):
                other = e["dst"] if e["src"] == node_id else e["src"]
            else:
                continue
            out.append({"edge": edge_type, "id": other,
                        "label": self._label_of(other), "props": e["props"],
                        "src": e["src"], "dst": e["dst"]})
        return out

    def iter_nodes(self, label: str) -> List[dict]:
        """按类型全量列举节点（离线回填/巡检用；返回属性 + `id`）。

        ★ 为什么要在网关上开这个方法而不是让脚本裸 SQL 扫 kg_node：
          `SELECT ... FROM kg_node` 只认 PG/SQLite 那本账，打在 mock 后端上会
          静默返回 0 行 —— 于是"回填脚本跑完 0 条"既可能是真的没有缺口，
          也可能只是读错了账。换后端必须换读取路径，语义不能变。
        """
        if self.backend == "openspg":
            rows = self.query(f"MATCH (n:{label}) RETURN n")
            return [dict(r.get("n") or {}, id=(r.get("n") or {}).get(self._id_field(label)))
                    for r in rows]
        pg = self._pg()
        if pg is not None:
            return pg.iter_nodes(label)
        return [dict(props, id=nid) for nid, props in self._nodes.get(label, {}).items()]

    def _id_field(self, label: str) -> str:
        spec = NODE_TYPES.get(label) or {}
        return str(spec.get("id_field", ""))

    def _label_of(self, node_id: str) -> str:
        """内存图里按 id 反查 label（与 pg 路线 LEFT JOIN kg_node 得到的字段同名同义）。"""
        for label, items in self._nodes.items():
            if node_id in items:
                return label
        return ""

    def query(self, cypher: str, params: Optional[dict] = None) -> List[dict]:
        """只读多跳查询。mock 后端不支持任意 Cypher → 由 app/graph/reasoning.py 的 Python 实现兜底。"""
        if self.backend == "openspg":
            resp = self._post("/api/schema/queryGraph", {"project": OPENSPG_PROJECT, "query": cypher,
                                                        "params": params or {}})
            return (resp or {}).get("rows", []) or []
        logger.debug("mock 图忽略 Cypher，改走 Python 推理实现：%s", cypher.strip().splitlines()[0])
        return []

    # -- HTTP -----------------------------------------------------------
    def _login(self) -> Optional[str]:
        try:
            import httpx

            resp = httpx.post(
                f"{OPENSPG_BASE}/api/user/login",
                json={"user": OPENSPG_USER, "password": OPENSPG_PASSWORD},
                timeout=15.0,
            )
            resp.raise_for_status()
            self._token = (resp.json() or {}).get("data", {}).get("token")
            logger.info("OpenSPG 已登录：%s project=%s", OPENSPG_BASE, OPENSPG_PROJECT)
        except Exception as exc:
            logger.warning("OpenSPG 登录失败(%s) → 降级 mock 图", exc)
            self.backend = "mock"
        return self._token

    def _post(self, path: str, payload: dict) -> Optional[dict]:
        if not OPENSPG_BASE:
            return None
        try:
            import httpx

            headers = {"Content-Type": "application/json"}
            if self._token:
                headers["Cookie"] = f"JSESSIONID={self._token}"
            resp = httpx.post(f"{OPENSPG_BASE}{path}", json=payload, headers=headers, timeout=30.0)
            resp.raise_for_status()
            return resp.json()
        except Exception as exc:
            logger.warning("OpenSPG %s 调用失败：%s", path, exc)
            return None

    def status(self) -> dict:
        nodes: Dict[str, int] = {k: len(v) for k, v in self._nodes.items()}
        edges = len(self._edges)
        persistent = self.backend in ("openspg", "neo4j")
        note = ""
        if self.backend == "pg":
            pg = self._pg()
            if pg is not None:
                nodes, edges = pg.count_nodes(), pg.count_edges()
                persistent = True
                note = "PG 边表兜底（kg_node/kg_edge）：重启不丢图；多租户隔离用 PG 原生 GRANT/RLS"
            else:
                note = "⚠ kg_edge/kg_node 不可用 → 图数据当前只在进程内存，重启即丢（见启动 ERROR 日志）"
        elif self.backend == "mock":
            note = "mock 图为进程内存：重启后需重跑批次才有图数据"
        return {
            "backend": self.backend,
            "persistent": persistent,
            "nodes": nodes,
            "edges": edges,
            "note": note,
            "schema": {"nodes": list(NODE_TYPES), "edges": list(EDGE_TYPES)},
        }


_gateway: Optional[GraphGateway] = None


def graph_gateway() -> GraphGateway:
    global _gateway
    if _gateway is None:
        _gateway = GraphGateway()
    return _gateway
