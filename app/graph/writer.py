"""图谱回写（确定性服务，**不由 Agent 直连 Cypher**，§5.3 / §8）。

四节点：Element / Source / License / Judgment
六边  ：FROM_SOURCE(来自) RESTRICTED_BY(受限于) JUDGED_AS(判定为)
        SAME_ORIGIN(同源·跨批次) REUSED_IN(复用于) LICENSE_GAP(缺口)

★ 建图原则：图像字节永不进图。元素节点携带 object_key(→MinIO) + vector_ref(→Milvus)。
★ 溯源字段 kg_task_id/kg_run_id 已在 schema 登记（core/schema/graph_schema.py），
  因此**不需要**、也**不允许**像现网那样"直连 Neo4j 用 Cypher 补写属性"（R4）。
★ 跨批次同源由确定性相似度阈值 + 反查产生，不靠 LLM 猜。
"""
from __future__ import annotations

import logging
import time
from typing import Dict, List, Optional

from sqlalchemy import select

from config import COLL_DINO, KG_PROVENANCE_FIELDS
from core.contracts import ElementLayer, Evidence, RetrievalResult
from core.storage import graph_gateway, vector_gateway
from database import NoFilterSession
from model import Element
from utils import generate_id, new_run_id

logger = logging.getLogger(__name__)


def write_element_graph(layers: List[ElementLayer], results: List[RetrievalResult],
                        run_id: Optional[str] = None, batch_id: str = "",
                        task_id: str = "") -> Dict[str, int]:
    """把一批元素与其证据写进关系账。返回写入计数。"""
    run_id = run_id or new_run_id()
    g = graph_gateway()
    prov = {"kg_task_id": task_id or generate_id("task_"), "kg_run_id": run_id,
            "batch_id": batch_id, "created_ts": int(time.time())}
    counts = {"Element": 0, "Source": 0, "License": 0, "Judgment": 0, "edges": 0}

    by_id = {l.element_id: l for l in layers}
    for res in results:
        layer = by_id.get(res.element_id)
        if layer is None:
            continue
        g.upsert_node("Element", layer.element_id, {
            "element_id": layer.element_id, "category": layer.category, "asset_id": layer.asset_id,
            "object_key": layer.rgba_key,                       # → MinIO（不是字节）
            "vector_ref": f"{COLL_DINO}:{layer.element_id}",    # → Milvus
            "brand": layer.brand, "conf": layer.conf,
            "risk_level": (res.hits[0].risk_level if res.hits else "low"),
            **prov,
        })
        counts["Element"] += 1

        for ev in res.hits:
            source_key = _source_key(ev.source_url, ev.domain)
            g.upsert_node("Source", source_key, {
                "source_key": source_key, "source_url": ev.source_url, "domain": ev.domain,
                "domain_type": ev.domain_type, "library_id": ev.exif_hit or ev.watermark_hit,
                **prov,
            })
            counts["Source"] += 1
            g.upsert_edge("FROM_SOURCE", layer.element_id, source_key, dict(prov, score=ev.final_score))
            counts["edges"] += 1

            license_key = _license_key(ev)
            g.upsert_node("License", license_key, {
                "license_key": license_key, "license_type": _license_type(ev),
                "scope": "commercial" if ev.domain_type == "copyright_stock" else "unknown",
                "is_editorial_only": ev.domain_type == "news", "territory": "CN",
                **prov,
            })
            counts["License"] += 1
            g.upsert_edge("RESTRICTED_BY", source_key, license_key, dict(prov, sim=ev.sim_global))
            counts["edges"] += 1

            if ev.risk_level == "manual":
                jid = generate_id("j_")
                g.upsert_node("Judgment", jid, {
                    "judgment_id": jid, "action": "pending", "reviewer": "",
                    "rationale": ev.rationale, "at_ts": int(time.time()), **prov,
                })
                counts["Judgment"] += 1
                g.upsert_edge("JUDGED_AS", layer.element_id, jid, prov)
                counts["edges"] += 1

    _link_same_origin(g, layers, prov)
    logger.info("图谱回写完成 run=%s %s", run_id, counts)
    return counts


def write_judgment(element_id: str, action: str, reviewer: str, rationale: str,
                   batch_id: str = "", run_id: str = "") -> str:
    """改判回写为判例（图谱推理第四条）。由 review 接口调用。"""
    g = graph_gateway()
    prov = {"kg_task_id": generate_id("task_"), "kg_run_id": run_id or new_run_id(),
            "batch_id": batch_id, "created_ts": int(time.time())}
    jid = generate_id("j_")
    g.upsert_node("Judgment", jid, {"judgment_id": jid, "action": action, "reviewer": reviewer,
                                    "rationale": rationale, "at_ts": int(time.time()), **prov})
    g.upsert_edge("JUDGED_AS", element_id, jid, prov)
    logger.info("改判已回写图谱：%s → %s（%s）", element_id, action, reviewer)
    return jid


def _link_same_origin(g, layers: List[ElementLayer], prov: dict) -> int:
    """跨批次同源（图谱唯一价值 = 复用）。

    确定性做法：拿元素向量回查全库，命中**不同 batch_id** 且 COSINE ≥ 同源阈值 → 连 SAME_ORIGIN。
    这一步不调 LLM：同源是可度量的事实，不是判断力问题。
    """
    from config import RISK_HIGH_TH

    vec = vector_gateway()
    linked = 0
    for layer in layers:
        if not layer.dino_fingerprint:
            continue
        from app.retrieval.service import _query_vector

        for hit in vec.search(COLL_DINO, _query_vector(layer, "dino"), top_k=20):
            other = hit.get("meta") or {}
            other_batch = str(other.get("batch_id", ""))
            if not other_batch or other_batch == layer.batch_id:
                continue
            if hit["score"] < RISK_HIGH_TH:
                continue
            g.upsert_edge("SAME_ORIGIN", layer.element_id, str(hit["id"]),
                          dict(prov, sim=round(hit["score"], 4)))
            linked += 1
    if linked:
        logger.info("跨批次同源连边 %d 条", linked)
    return linked


def _source_key(url: str, domain: str) -> str:
    from core.models.stub_ocr import classify_domain

    d = classify_domain(url)
    host = d["domain"] or domain or "unknown"
    tail = url.rstrip("/").split("/")[-1] if url else "noid"
    return f"{host}#{tail}"[:200]


def _license_key(ev: Evidence) -> str:
    return {"copyright_stock": "RF-standard", "news": "RM-editorial",
            "social": "ugc-unknown"}.get(ev.domain_type, "unknown")


def _license_type(ev: Evidence) -> str:
    return {"copyright_stock": "RF", "news": "RM", "social": "unknown"}.get(ev.domain_type, "unknown")
