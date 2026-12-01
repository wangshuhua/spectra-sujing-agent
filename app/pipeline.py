"""端到端流水线（§8 数据流，一条函数串起 L1→L5）。

ZIP/图 → L1 batch 台账(PG)+原图(MinIO)+sha256 幂等
       → L2 三路证据合并分解 → element 行 + mask/RGBA(MinIO)
            [人工框选修正 → 只重算该元素 → 回写 L4]
       → 特征（DINOv2 + Chinese-CLIP + logo）→ Milvus upsert（幂等键 sha256+model_ver）
       → L3 双路召回 + LoFTR 校验 → evidence 行
            灰色带 → §4 Agent（≤3 轮 / ≤15s / 全留痕 agent_trace）
       → 图谱回写（确定性服务）：四类节点 + 六类边
       → L4 三级判定 + 组合推理 → risk_level
       → L5 CSV/报告 + 复核工作台 → review 回流 → §7 阈值更新

层间只传 ElementLayer / Evidence 两类对象 → 任一层可单独评测、替换、或整层降级为纯人工。
"""
from __future__ import annotations

import logging
import time
from typing import Dict, List, Optional

from sqlalchemy import select

from config import COLL_DINO, mock_mode
from contexts import ctx_batch_id, ctx_run_id
from core.contracts import BatchSummary, ElementLayer, RetrievalResult
from app.decompose.service import create_batch, decompose_asset, ingest_zip
from app.embed.service import embed_elements, ensure_model_registry
from app.graph.writer import write_element_graph
from app.queue.service import enqueue, run_pipeline
from app.retrieval.library import load_reference_pool
from app.retrieval.service import retrieve_batch
from app.risk.exporter import export_agent_trace_csv, export_evidence_csv, export_report
from app.risk.service import combine_asset, persist_evidences, write_asset_risk
from database import NoFilterSession
from model import Asset
from utils import generate_id, new_run_id

logger = logging.getLogger(__name__)


def run_batch(name: str, zip_bytes: bytes, enable_agent: bool = True,
              seed_pool: Optional[Dict[str, ElementLayer]] = None,
              use_queue: bool = False) -> BatchSummary:
    started = time.time()
    run_id = new_run_id()
    ctx_run_id.set(run_id)
    ensure_model_registry()

    # 候选池：调用方没显式给 seed_pool 时，默认拿**底库参照**当候选
    # （否则 seed_pool 恒空 → 证据来源全是 seed://<id> 占位，
    #   真实图库来源/域名一条都出不来，详见 app/retrieval/library.py 头注）
    if seed_pool is None:
        seed_pool = load_reference_pool()

    # L1
    batch_id = create_batch(name, zip_bytes)
    asset_ids = ingest_zip(batch_id, zip_bytes)

    # L2 + 特征 + L3（逐素材推进，失败只重跑该素材）
    all_layers: List[ElementLayer] = []
    results_by_asset: Dict[str, List[RetrievalResult]] = {}

    embed_counts: Dict[str, int] = {"skipped_no_pixels": 0, "skipped_embed_failed": 0,
                                    COLL_DINO: 0}

    def handle(asset_id: str) -> None:
        layers = decompose_asset(asset_id, run_id=run_id)
        if layers:
            counts = embed_elements(layers)
            # 逐元素跳过的计数在**这里**聚合（embed_elements 内部已按元素记账）
            for k in ("skipped_no_pixels", "skipped_embed_failed", COLL_DINO):
                embed_counts[k] += int(counts.get(k, 0) or 0)
            # 只检索**真的进了向量库**的元素：被跳过的元素没有查询向量，
            # 让它参与检索只会产出 similarity=0 的假证据（污染判同台账）。
            embedded_ids = set(counts.get("embedded_ids") or [])
            target = [l for l in layers if not l.extra.get("pixels_degraded")] \
                if not embedded_ids else [l for l in layers if l.element_id in embedded_ids]
            res = retrieve_batch(target, seed_pool=seed_pool, enable_agent=enable_agent)
            all_layers.extend(layers)
            results_by_asset[asset_id] = res

    if use_queue:
        enqueue(batch_id, asset_ids, stage="decompose")
        run_pipeline(batch_id, asset_ids,
                     handler=lambda task: handle(task["asset_id"]))
    else:
        for asset_id in asset_ids:
            try:
                handle(asset_id)
            except Exception as exc:
                logger.exception("素材 %s 处理失败（继续下一张）：%s", asset_id, exc)

    # 图谱回写（确定性服务，不由 Agent 直连）
    flat_results = [r for rs in results_by_asset.values() for r in rs]
    graph_counts = write_element_graph(all_layers, flat_results, run_id=run_id, batch_id=batch_id) if flat_results else {}

    # L4 组合推理 + 证据落库
    risk_counts: Dict[str, int] = {}
    for asset_id, res in results_by_asset.items():
        verdict = combine_asset(res)
        write_asset_risk(asset_id, verdict["risk_level"])
        risk_counts[verdict["risk_level"]] = risk_counts.get(verdict["risk_level"], 0) + 1
    evidence_rows = persist_evidences(flat_results)

    # L5 导出
    manual_count = sum(1 for r in flat_results if r.escalated_to_human)
    summary = BatchSummary(
        batch_id=batch_id, asset_total=len(asset_ids), element_total=len(all_layers),
        evidence_total=evidence_rows, risk_counts=risk_counts, manual_count=manual_count,
        skipped_no_pixels=embed_counts["skipped_no_pixels"],
        skipped_embed_failed=embed_counts["skipped_embed_failed"],
        embedded_total=embed_counts[COLL_DINO],
        elapsed_seconds=round(time.time() - started, 3), mock_mode=mock_mode(),
    )
    exports = {}
    if evidence_rows:
        exports.update(export_evidence_csv(batch_id))
        exports.update(export_agent_trace_csv(batch_id))
    exports.update(export_report(batch_id, {
        **summary.model_dump(), "graph": graph_counts,
        "compare_total": sum(r.compare_count for r in flat_results),
    }))
    summary.mock_mode = {**summary.mock_mode, "exports": exports}
    _finish_batch(batch_id, summary)
    logger.info("批次完成 %s：%s", batch_id, summary.model_dump(exclude={"mock_mode"}))
    return summary


def refix_element(element_id: str, bbox: dict, category: str) -> Dict[str, object]:
    """人工框选修正 → **只重算该元素** → 回写 L4（§8）。"""
    from app.embed.service import embed_elements
    from app.retrieval.service import retrieve_element
    from core.contracts import BBox
    from model import Element

    s = NoFilterSession()
    try:
        row = s.get(Element, element_id)
        if row is None:
            raise ValueError(f"element 不存在：{element_id}")
        layer = ElementLayer(
            element_id=row.element_id, asset_id=row.asset_id, batch_id=row.batch_id,
            category=category, bbox=BBox(**bbox), crop_ratio=row.crop_ratio,
            source_path=row.source_path, conf=row.conf, mask_key=row.mask_key, rgba_key=row.rgba_key,
            brand=row.brand, source_domain=row.source_domain,
            is_copyright_stock=row.is_copyright_stock, license_status=row.license_status,
            is_manual_fixed=True,
        )
        row.bbox = bbox
        row.category = category
        row.is_manual_fixed = True
        from datetime import datetime

        from contexts import ctx_update_by

        row.reviewer = ctx_update_by.get() or "unknown"
        row.fixed_at = datetime.now()
        s.commit()
    finally:
        s.close()

    embed_elements([layer])
    result = retrieve_element(layer)
    persist_evidences([result])
    logger.info("人工修正后重算完成：%s（风险=%s）", element_id,
                result.hits[0].risk_level if result.hits else "low")
    return {"element_id": element_id, "recomputed": True,
            "risk_level": result.hits[0].risk_level if result.hits else "low",
            "compare_count": result.compare_count}


def _finish_batch(batch_id: str, summary: BatchSummary) -> None:
    s = NoFilterSession()
    try:
        from model import Batch

        b = s.get(Batch, batch_id)
        if b:
            b.state = "done" if summary.asset_total else "partial"
            s.commit()
    except Exception:
        s.rollback()
    finally:
        s.close()


def list_assets(batch_id: str) -> List[Dict[str, object]]:
    s = NoFilterSession()
    try:
        return [{"asset_id": a.asset_id, "filename": a.filename, "sha256": a.sha256,
                 "object_key": a.object_key, "width": a.width, "height": a.height,
                 "risk_level": a.risk_level}
                for a in s.scalars(select(Asset).where(Asset.batch_id == batch_id)).all()]
    finally:
        s.close()
