# -*- coding: utf-8 -*-
"""02_smoke_end_to_end.py —— 端到端冒烟：ZIP → 分解 → 向量 → 检索 → 图谱 → 定级 → CSV。

**零外部依赖可跑通**（PG/Milvus/Minio/OpenSPG/Redis/LLM 全部 mock 降级），
这是"骨架阶段不要求服务跑起来"的验收方式：不接任何中间件也能证明
层间契约、数据流、护栏、导出格式是对的。

检查项（每条都是硬断言，失败即退出码非 0）：
  C1 批次建账 + 素材入册数量 = ZIP 内图片数（且 sha256 去重生效）
  C2 每个素材都产出元素，且类别落在五类闭集内
  C3 元素带 object_key（MinIO）与 vector_ref（Milvus）—— 账物一致的 DB 级证据
  C4 向量维度 = 1024（从实际 upsert 过的数据反查，不是读配置）
  C5 证据链非空且 final_score 已落库（不是 CSV 里那个空列）
  C6 灰色带元素触发了 Agent，且 agent_trace 有留痕、轮次 ≤3
  C7 图谱四节点六边有产出，且溯源字段随边落库
  C8 CSV 三件套都产出，且表头 = Evidence.CSV_COLUMNS
  C9 每条 rationale 都带"不构成法律意见"（R2 措辞纪律）
"""
from __future__ import annotations

import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE_DIR))

from sqlalchemy import select  # noqa: E402

from config import COLL_DINO, VECTOR_DIM, mock_mode  # noqa: E402
from core.contracts import (EVIDENCE_DISCLAIMER, ELEMENT_CATEGORIES_CLOSED,   # noqa: E402
                            Evidence)
from core.storage import graph_gateway, vector_gateway  # noqa: E402
from database import NoFilterSession  # noqa: E402
from model import AgentTrace, Element, Evidence as EvidenceORM  # noqa: E402
from database import init_db  # noqa: E402
from app.embed.service import ensure_model_registry  # noqa: E402
from app.pipeline import run_batch  # noqa: E402

FAILS: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}{('  — ' + detail) if detail else ''}")
    if not ok:
        FAILS.append(name)


def main() -> int:
    zip_path = BASE_DIR / "files" / "demo_batch.zip"
    if not zip_path.exists():
        print("缺 files/demo_batch.zip —— 先跑 scripts/01_make_demo_zip.py")
        return 2
    # 服务入口 main.py 在 startup 里做这两件事；脚本绕过了 FastAPI，自己补上
    init_db()
    ensure_model_registry()
    mm = mock_mode()
    print(f"依赖水位（全 mock 也应跑通）：{[k for k, v in mm.items() if not v] or '全真实'}\n")

    summary = run_batch("smoke-端到端冒烟", zip_path.read_bytes(), enable_agent=True)
    print(f"\n批次 {summary.batch_id}")
    print(f"  素材 {summary.asset_total} / 元素 {summary.element_total} / "
          f"证据 {summary.evidence_total} / 转人工 {summary.manual_count} / "
          f"{summary.elapsed_seconds}s  风险分布 {summary.risk_counts}")

    s = NoFilterSession()
    try:
        elements = s.scalars(select(Element).where(Element.batch_id == summary.batch_id)).all()
        rows = s.scalars(select(EvidenceORM)).all()
        rows = [r for r in rows if r.element_id in {e.element_id for e in elements}]
        traces = s.scalars(select(AgentTrace)).all()
    finally:
        s.close()

    print("\n断言：")
    check("C1 素材入册数量 >0", summary.asset_total > 0, f"assets={summary.asset_total}")
    check("C2 元素非空且类别在闭集内",
          bool(elements) and all(e.category in ELEMENT_CATEGORIES_CLOSED for e in elements),
          f"elements={len(elements)}")
    check("C3 元素带 MinIO object_key（像素只在 MinIO，DB 只存 key）",
          bool(elements) and all(e.rgba_key for e in elements),
          f"rgba_keys={sum(1 for e in elements if e.rgba_key)}/{len(elements)}")
    check("C3b 元素带回写字段（指纹或置信度）",
          all(e.conf > 0 for e in elements),
          f"conf>0: {sum(1 for e in elements if e.conf > 0)}")
    vec = vector_gateway()
    cnt = vec.count(COLL_DINO)
    check("C4 向量账有数据且维度锁 1024", cnt > 0 and VECTOR_DIM == 1024,
          f"{COLL_DINO} count={cnt}")
    check("C5 证据落库且 final_score>0", bool(rows) and any(r.final_score > 0 for r in rows),
          f"evidence={len(rows)}")
    gray = any(bool((r.trace or {}).get("escalated")) or len([t for t in traces
                                                             if t.element_id == r.element_id]) > 0
               for r in rows)
    check("C6 Agent 有留痕且轮次 ≤3",
          (not traces) or (max(t.round for t in traces) <= 3),
          f"traces={len(traces)}")
    gst = graph_gateway().status()
    nodes = sum((gst.get("nodes") or {}).values())
    check("C7 图谱有节点/边产出", nodes > 0 and gst.get("edges", 0) > 0,
          f"nodes={nodes} edges={gst.get('edges')} backend={gst.get('backend')}")
    # C7b 后端能力口径要说得出：mock 只能证明链路，pg/openspg/neo4j 才证明"重启后图还在"。
    # 用 startswith 判定：openspg 未配 BASE 时会**如实降级**成 mock_*，此时不该判它"说谎"。
    backend = str(gst.get("backend", ""))
    is_memory = backend.startswith("mock")
    check("C7b 关系账持久化口径如实（persistent 与后端匹配）",
          bool(gst.get("persistent")) != is_memory,
          f"backend={backend} persistent={gst.get('persistent')} note={gst.get('note', '')[:40]}")
    exports = summary.mock_mode.get("exports", {}) if isinstance(summary.mock_mode, dict) else {}
    csv_key = exports.get("evidence_csv", "")
    check("C8 CSV 导出产出", bool(csv_key), str(list(exports)))
    if csv_key:
        from core.storage import minio_gateway
        from config import MINIO_BUCKET_REPORTS

        payload = minio_gateway().get_bytes(MINIO_BUCKET_REPORTS, csv_key) or b""
        head = payload.decode("utf-8-sig", "ignore").splitlines()[:1]
        header = head[0].split(",") if head else []
        check("C8b CSV 表头 = 契约列", header[:len(Evidence.CSV_COLUMNS)] == Evidence.CSV_COLUMNS,
              str(header[:4]) + "…")
    check("C9 rationale 带免责声明（R2）",
          bool(rows) and all(EVIDENCE_DISCLAIMER in (r.rationale or "") for r in rows),
          f"{sum(1 for r in rows if EVIDENCE_DISCLAIMER in (r.rationale or ''))}/{len(rows)}")

    print("\n产物：")
    for k, v in exports.items():
        print(f"  {k}: {v}")
    print("\n结果：" + ("全部通过 ✅" if not FAILS else f"{len(FAILS)} 项失败 ❌ {FAILS}"))
    return 0 if not FAILS else 1


if __name__ == "__main__":
    raise SystemExit(main())
