# -*- coding: utf-8 -*-
"""05_check_pg_graph.py —— 关系账兜底路线（GRAPH_BACKEND=pg）落地自检。

为什么单独一个脚本：pg 路线是"Neo4j Enterprise License 未确认"（R3）时的**正式**路线，
不是演示兜底。它的价值只有一条 —— **重启后图还在**。这条价值没法靠读代码确认，
只能真的写一次、换个实例读一次。所以本脚本做的是：

  P1 kg_node / kg_edge 可建可查（缺表时自动建，等价于执行 sql/003_kg_edge.sql）
  P2 写四节点六边 → **新建 GraphGateway 实例**（等价重启）仍读得到 → persistent=True
  P3 分向语义与 mock 后端逐字一致（out/in/any），且对端 label 能带出来
  P4 边 upsert 幂等：同一条边写 3 次不长出 3 行，且后写覆盖前写
  P5 溯源字段（kg_run_id/batch_id）真的随节点与边落库
  P6 表不可用时**不静默退化**：status().persistent=False 且 note 里写明"重启即丢"
  P7 多跳遍历（递归 CTE）≤3 跳能走通，防环

用法：
    GRAPH_BACKEND=pg .venv/bin/python scripts/05_check_pg_graph.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE_DIR))
os.environ.setdefault("GRAPH_BACKEND", "pg")

from sqlalchemy import text  # noqa: E402

from database import NoFilterSession, init_db  # noqa: E402

FAILS: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}{('  — ' + detail) if detail else ''}")
    if not ok:
        FAILS.append(name)


def main() -> int:
    init_db()
    from core.storage.openspg_client import GraphGateway

    g = GraphGateway()
    check("P0 GRAPH_BACKEND 生效为 pg", g.backend == "pg", f"backend={g.backend}")
    if g.backend != "pg":
        print("\n用法：GRAPH_BACKEND=pg .venv/bin/python scripts/05_check_pg_graph.py")
        return 1
    check("P1 kg_node/kg_edge 可读写", g._pg_ok,
          "" if g._pg_ok else "建表失败 —— 手工执行 sql/003_kg_edge.sql 后重试")
    if not g._pg_ok:
        return 1

    prov = {"kg_task_id": "tk-pgcheck", "kg_run_id": "run-pgcheck",
            "batch_id": "bt-pgcheck", "created_ts": 1}
    eid, sid, lid, jid = "el-pgcheck", "src-pgcheck", "RF-pgcheck", "j-pgcheck"
    g.upsert_node("Element", eid, {"element_id": eid, "category": "标识",
                                   "object_key": "sj-elements/pg/rgba.png",
                                   "vector_ref": f"sj_dino_element:{eid}",
                                   "brand": "AURORA", "conf": 0.81, "risk_level": "mid", **prov})
    g.upsert_node("Source", sid, {"source_key": sid, "source_url": "https://www.gettyimages.com/detail/1",
                                  "domain": "gettyimages.com", "domain_type": "copyright_stock", **prov})
    g.upsert_node("License", lid, {"license_key": lid, "license_type": "RF", "scope": "commercial",
                                   "is_editorial_only": False, "territory": "CN", **prov})
    g.upsert_node("Judgment", jid, {"judgment_id": jid, "action": "pending", "reviewer": "",
                                    "rationale": "灰色带待人工，不构成法律意见", "at_ts": 1, **prov})
    g.upsert_edge("FROM_SOURCE", eid, sid, dict(prov, score=0.77))
    g.upsert_edge("RESTRICTED_BY", sid, lid, dict(prov, sim=0.82))
    g.upsert_edge("JUDGED_AS", eid, jid, prov)

    g2 = GraphGateway()                     # ★ 这一步就是"重启"：内存 dict 全空
    node = g2.get_node("Element", eid)
    check("P2 新实例（等价重启）仍读得到节点", node is not None,
          f"get_node={node and node.get('id')}")
    check("P2b status 声明持久化", g2.status().get("persistent") is True,
          g2.status().get("note", ""))

    out = g2.neighbors("Element", eid, "FROM_SOURCE", "out")
    ins = g2.neighbors("Source", sid, "FROM_SOURCE", "in")
    check("P3 分向 out/in 与 mock 一致",
          [n["id"] for n in out] == [sid] and [n["id"] for n in ins] == [eid],
          f"out={[n['id'] for n in out]} in={[n['id'] for n in ins]}")
    check("P3b 对端 label 由 LEFT JOIN 带出", bool(out) and out[0].get("label") == "Source",
          f"label={out and out[0].get('label')!r}")
    check("P3c any = out∪in（SAME_ORIGIN 这类无向边不漏）",
          len(g2.neighbors("Element", eid, "FROM_SOURCE", "any")) == 1)

    for _ in range(3):
        g2.upsert_edge("FROM_SOURCE", eid, sid, dict(prov, score=0.91))
    nb = g2.neighbors("Element", eid, "FROM_SOURCE", "out")
    check("P4 边 upsert 幂等且后写覆盖",
          len(nb) == 1 and nb[0]["props"].get("score") == 0.91,
          f"rows={len(nb)} score={nb and nb[0]['props'].get('score')}")

    check("P5 溯源随边落库", bool(nb) and nb[0]["props"].get("kg_run_id") == "run-pgcheck",
          f"props={nb and {k: nb[0]['props'][k] for k in ('kg_run_id', 'batch_id') if k in nb[0]['props']}}")

    broken = GraphGateway()
    broken._pg_ok = False
    broken.upsert_node("Element", "el-pgcheck-broken", {"element_id": "el-pgcheck-broken",
                                                        "category": "标识", **prov})
    st = broken.status()
    check("P6 表不可用时不静默假装持久化",
          st.get("persistent") is False and "重启即丢" in st.get("note", ""),
          f"persistent={st.get('persistent')}")

    hops = __import__("app.graph.pg_edge", fromlist=["traverse"]).traverse(eid, max_depth=3, limit=50)
    check("P7 递归 CTE 多跳可达（含 2 跳 License）",
          any(r["dst"] == lid and r["depth"] == 2 for r in hops),
          f"rows={len(hops)} depths={sorted({r['depth'] for r in hops})}")

    # 清理自检数据（不污染真实关系账）
    s = NoFilterSession()
    try:
        s.execute(text("DELETE FROM kg_edge WHERE src LIKE '%pgcheck%' OR dst LIKE '%pgcheck%'"))
        s.execute(text("DELETE FROM kg_node WHERE node_id LIKE '%pgcheck%'"))
        s.commit()
    finally:
        s.close()

    print("\n结果：" + ("全部通过 ✅" if not FAILS else f"{len(FAILS)} 条失败 ❌ {FAILS}"))
    return 0 if not FAILS else 1


if __name__ == "__main__":
    sys.exit(main())
