"""关系账兜底路线：PG 边表 + 递归 CTE（R3 的规避方案 / 轻量路线）。

适用：Neo4j Enterprise License 未确认，或"不允许复用现网平台组件"时（§12-3 工期 +5d 的那条）。
- ≤3 跳完全够（赛题推理需求只有 2 跳）；
- 推荐替代 = **Apache AGE**：graph 间 schema 级物理隔离 + PG 原生 GRANT/RLS 直接给多租户权限，且不额外收费。

★ 这条路线顺手解决了现网"分割不清晰"的根因（权限层缺失）：
  PG 的 GRANT/RLS 是现成的多租户隔离手段，比"拿属性过滤当隔离"更正。

★ 与 core/storage/openspg_client.py::GraphGateway 的关系：
  `GRAPH_BACKEND=pg` 时，GraphGateway 的 upsert_node/upsert_edge/get_node/neighbors
  **全部转调本模块**（节点落 kg_node、边落 kg_edge），因此重启不丢图。
  本模块只依赖 database，不得反向 import core.storage（避免循环依赖）。
"""
from __future__ import annotations

import json
import logging
from typing import Dict, List, Optional

from sqlalchemy import text

from database import NoFilterSession, engine

logger = logging.getLogger(__name__)


def _is_pg() -> bool:
    return engine.url.get_backend_name() == "postgresql"


def _props_col() -> str:
    """PG 用 jsonb；非 PG（本地开发 SQLite）退化成 TEXT 存 JSON 字符串。

    ⚠ 生产关系账必须落 PG：jsonb 才能建 GIN 索引、才能让 GRANT/RLS 生效。
    """
    return "props::text" if _is_pg() else "props"


def _props_bind() -> str:
    return "CAST(:p AS jsonb)" if _is_pg() else ":p"

# 2~3 跳遍历（防环靠 path 数组）。★ PG 语法要点：
#   种子分支的常量列必须显式 CAST，否则递归 UNION 两侧类型推不出来；
#   path 用 varchar[]，防环判断用 `NOT e.src = ANY(w.path)`。
# 非 PG 方言（本地 SQLite 开发）走 _traverse_python() —— 递归 CTE 的 ARRAY/ANY 不是 SQL 标准。
RECURSIVE_CTE_2HOP = """
WITH RECURSIVE walk AS (
    SELECT e.src AS src, e.type AS type, e.dst AS dst,
           1 AS depth,
           CAST(ARRAY[e.src] AS varchar(64)[]) AS path,
           e.props AS props
      FROM kg_edge e WHERE e.src = :start
  UNION ALL
    SELECT e.src, e.type, e.dst,
           w.depth + 1,
           w.path || CAST(e.src AS varchar(64)),
           e.props
      FROM kg_edge e JOIN walk w ON e.src = w.dst
     WHERE w.depth < :max_depth
       AND NOT e.src = ANY(w.path)
)
SELECT dst, type, depth, props::text FROM walk ORDER BY depth LIMIT :lim
"""


def upsert_edge(src: str, etype: str, dst: str, props: Optional[dict] = None,
                kg_run_id: str = "") -> None:
    s = NoFilterSession()
    try:
        s.execute(
            text("INSERT INTO kg_edge(src,type,dst,props,kg_run_id) "
                 f"VALUES(:s,:t,:d,{_props_bind()},:r) "
                 "ON CONFLICT (src,type,dst) DO UPDATE SET props=EXCLUDED.props, kg_run_id=EXCLUDED.kg_run_id"),
            {"s": src, "t": etype, "d": dst,
             "p": json.dumps(props or {}, ensure_ascii=False, default=str), "r": kg_run_id},
        )
        s.commit()
    except Exception as exc:
        s.rollback()
        logger.warning("kg_edge 写入失败（未建表？执行 sql/003_kg_edge.sql）：%s", exc)
    finally:
        s.close()


def traverse(start: str, max_depth: int = 2, limit: int = 100) -> List[Dict[str, object]]:
    """有向多跳遍历（默认 2 跳；赛题四条推理最多 2 跳）。返回 [{dst,type,depth,props}] 按 depth 升序。"""
    if not _is_pg():
        return _traverse_python(start, max_depth, limit)
    s = NoFilterSession()
    try:
        rows = s.execute(text(RECURSIVE_CTE_2HOP),
                         {"start": start, "max_depth": max_depth, "lim": limit}).fetchall()
        return [{"dst": r[0], "type": r[1], "depth": r[2], "props": json.loads(r[3] or "{}")} for r in rows]
    except Exception as exc:
        logger.warning("kg_edge 遍历失败：%s", exc)
        return []
    finally:
        s.close()


def _traverse_python(start: str, max_depth: int, limit: int) -> List[Dict[str, object]]:
    """非 PG 方言（本地 SQLite 开发）用 BFS 复现同一语义：有向、按 depth 升序、防环。

    ★ 与 CTE 版本必须同结果 —— 单测两条路都跑，避免"本地能跑、上 PG 就变样"。
    """
    frontier = [start]
    seen = {start}
    out: List[Dict[str, object]] = []
    for depth in range(1, max_depth + 1):
        if not frontier or len(out) >= limit:
            break
        nxt: List[str] = []
        for node in frontier:
            for nb in neighbors(node, edge_type="*", direction="out", limit=limit - len(out)):
                if nb["id"] in seen:
                    continue
                seen.add(nb["id"])
                out.append({"dst": nb["id"], "type": nb["edge"], "depth": depth, "props": nb["props"]})
                nxt.append(nb["id"])
                if len(out) >= limit:
                    break
        frontier = nxt
    return out


# ---------------------------------------------------------------------------
# 节点属性表（kg_node）—— pg 后端下节点也必须落库，否则重启后子图全空
# ---------------------------------------------------------------------------
def upsert_node(label: str, node_id: str, props: Optional[dict] = None,
                kg_run_id: str = "") -> None:
    s = NoFilterSession()
    try:
        s.execute(
            text("INSERT INTO kg_node(label,node_id,props,kg_run_id) "
                 f"VALUES(:l,:n,{_props_bind()},:r) "
                 "ON CONFLICT (label,node_id) DO UPDATE SET props=EXCLUDED.props, kg_run_id=EXCLUDED.kg_run_id"),
            {"l": label, "n": node_id,
             "p": json.dumps(props or {}, ensure_ascii=False, default=str), "r": kg_run_id},
        )
        s.commit()
    except Exception as exc:
        s.rollback()
        logger.warning("kg_node 写入失败（未建表？执行 sql/003_kg_edge.sql）：%s", exc)
    finally:
        s.close()


def get_node(label: str, node_id: str) -> Optional[dict]:
    """返回节点属性 + `label`/`id` 两个定位字段（子图接口按这两列去重与画图）。"""
    s = NoFilterSession()
    try:
        row = s.execute(text(f"SELECT {_props_col()} FROM kg_node WHERE label=:l AND node_id=:n"),
                        {"l": label, "n": node_id}).fetchone()
        if row is None:
            return None
        props = json.loads(row[0] or "{}")
        props["label"] = label
        props["id"] = node_id
        return props
    except Exception as exc:
        logger.warning("kg_node 读取失败：%s", exc)
        return None
    finally:
        s.close()


# ---------------------------------------------------------------------------
# 单跳邻居（严格分向，语义与 GraphGateway mock 分支逐字对齐）
# ---------------------------------------------------------------------------
def _neighbor_sql(direction: str, any_type: bool = False) -> str:
    """对端 label 由 kg_node LEFT JOIN 带出（前端画子图要用；查不到留空串，不阻塞出边）。"""
    col = _props_col()
    key, other = ("src", "dst") if direction == "out" else ("dst", "src")
    tclause = "" if any_type else " AND e.type = :t"
    return (
        f"SELECT e.src, e.type, e.dst, e.{col}, n.label "
        f"FROM kg_edge e LEFT JOIN kg_node n ON n.node_id = e.{other} "
        f"WHERE e.{key} = :n{tclause} LIMIT :lim"
    )


def neighbors(node_id: str, edge_type: str, direction: str = "out", limit: int = 500) -> List[Dict[str, object]]:
    """direction: out=只看向外的边 / in=只看向内的边 / any=两侧并集。

    ★ 不在此处偷偷放宽方向：SAME_ORIGIN 这类语义无向的边由调用方显式传 "any"，
      这样 mock 与 PG 两条路线的"谁指向谁"行为完全一致。
    """
    if direction not in ("out", "in", "any"):
        raise ValueError(f"direction 只能是 out|in|any，收到 {direction!r}")
    dirs = ("out", "in") if direction == "any" else (direction,)
    # edge_type="*" = 不限边类型（多跳 BFS 用）；业务调用一律显式传六边之一，别拿 * 偷懒
    any_type = edge_type == "*"
    s = NoFilterSession()
    out: List[Dict[str, object]] = []
    try:
        for d in dirs:
            sql = _neighbor_sql(d, any_type)
            params = {"n": node_id, "lim": limit} if any_type else {"n": node_id, "t": edge_type, "lim": limit}
            for src, etype, dst, raw, nb_label in s.execute(text(sql), params).fetchall():
                # 对端 out=dst / in=src。★ 用列名解包而非位置下标猜：
                #   上一版写成 r[1]，把边类型当成了节点 id，in 方向直接返回 "FROM_SOURCE"。
                other = dst if d == "out" else src
                out.append({"edge": etype, "id": other, "label": nb_label or "",
                            "props": json.loads(raw or "{}"), "src": src, "dst": dst})
        return out
    except Exception as exc:
        logger.warning("kg_edge 邻居查询失败：%s", exc)
        return []
    finally:
        s.close()


def iter_nodes(label: str) -> List[Dict[str, object]]:
    """按类型全量列举节点属性（离线回填用）。返回 [{...props, id}]。"""
    s = NoFilterSession()
    try:
        rows = s.execute(text(f"SELECT node_id, {_props_col()} FROM kg_node WHERE label=:l"),
                         {"l": label}).fetchall()
        out: List[Dict[str, object]] = []
        for nid, raw in rows:
            props = json.loads(raw or "{}")
            props["id"] = nid
            out.append(props)
        return out
    except Exception as exc:
        logger.warning("kg_node 列举失败：%s", exc)
        return []
    finally:
        s.close()


def count_nodes() -> Dict[str, int]:
    s = NoFilterSession()
    try:
        rows = s.execute(text("SELECT label, COUNT(1) FROM kg_node GROUP BY label")).fetchall()
        return {r[0]: int(r[1]) for r in rows}
    except Exception:
        return {}
    finally:
        s.close()


def count_edges() -> int:
    s = NoFilterSession()
    try:
        return int(s.execute(text("SELECT COUNT(1) FROM kg_edge")).scalar() or 0)
    except Exception:
        return 0
    finally:
        s.close()


def _sqlite_ddl() -> List[str]:
    """把 PG DDL 降到 SQLite 方言（仅本地开发/冒烟用；jsonb → TEXT）。"""
    from core.schema.graph_schema import PG_EDGE_TABLE_DDL

    out = []
    for stmt in PG_EDGE_TABLE_DDL.split(";"):
        stmt = stmt.strip()
        if not stmt:
            continue
        stmt = (stmt.replace("'{}'::jsonb", "'{}'")                 # ★ 先去掉 PG cast，否则 jsonb→TEXT 会留下 '{}':TEXT
                    .replace("jsonb", "TEXT")
                    .replace("timestamp", "TEXT")
                    .replace("now()", "CURRENT_TIMESTAMP"))
        out.append(stmt)
    return out


def _rebuild_stale_tables() -> bool:
    """结构不符（老版本方言转换 bug 留下的 kg_* 表）时重建。

    ⚠ 只在全空时删，绝不带走已经落库的关系账；生产以 sql/003_kg_edge.sql 工单为准。
    """
    s = NoFilterSession()
    try:
        for tbl in ("kg_edge", "kg_node"):
            try:
                n = int(s.execute(text(f"SELECT COUNT(1) FROM {tbl}")).scalar() or 0)
            except Exception:
                n = 0                      # 表不存在/结构不兼容 → 重建
            if n:
                logger.warning("%s 已有 %d 行，跳过重建（结构若不符请手工执行 sql/003_kg_edge.sql）", tbl, n)
                return False
            s.execute(text(f"DROP TABLE IF EXISTS {tbl}"))
        s.commit()
        return True
    except Exception:
        s.rollback()
        return False
    finally:
        s.close()


def ensure_tables() -> bool:
    """兜底建表（幂等）。生产以 sql/003_kg_edge.sql 为准，这里只解决"忘了执行工单"的开发期体验。"""
    if _is_pg():
        from core.schema.graph_schema import PG_EDGE_TABLE_DDL

        stmts = [x for x in PG_EDGE_TABLE_DDL.split(";") if x.strip()]
    else:
        logger.warning("非 PG 方言（%s）→ kg_edge/kg_node 以 TEXT 存 props，仅供本地开发；生产必须 PG + jsonb",
                       engine.url.get_backend_name())
        stmts = _sqlite_ddl()
    _rebuild_stale_tables()
    s = NoFilterSession()
    try:
        for stmt in stmts:
            s.execute(text(stmt))
        s.commit()
        return True
    except Exception as exc:
        s.rollback()
        logger.warning("kg_edge/kg_node 建表失败：%s —— 请手工执行 sql/003_kg_edge.sql", exc)
        return False
    finally:
        s.close()


def is_available() -> bool:
    """kg_edge/kg_node 是否真的可读写（用于状态接口，不抛异常）。"""
    s = NoFilterSession()
    try:
        s.execute(text("SELECT 1 FROM kg_edge LIMIT 1"))
        s.execute(text("SELECT 1 FROM kg_node LIMIT 1"))
        return True
    except Exception:
        return False
    finally:
        s.close()
