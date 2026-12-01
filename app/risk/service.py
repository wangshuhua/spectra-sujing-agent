"""L4 三级判定 + 素材级组合推理（§6 末段 / §8）。

三级：**高 / 中 / 低**（+ `manual` 转人工）。
组合推理：单元素定级 → 素材级定级（"任一元素高风险 ⇒ 整图高风险"是硬规则，
不可被"其余元素都干净"平均掉——这是法务口径，不是算法口径）。

★ 措辞纪律：`risk_level` 表述为**技术证据强度**，输出里必须带"不构成法律意见"，
  免责常驻（L5）。
"""
from __future__ import annotations

import logging
from collections import Counter
from typing import Dict, List, Optional

from sqlalchemy import select

from config import RISK_HIGH_TH, RISK_MID_TH
from core.contracts import ElementLayer, Evidence, RetrievalResult
from database import NoFilterSession
from model import Asset, Evidence as EvidenceORM
from utils import generate_id

logger = logging.getLogger(__name__)

DISCLAIMER = (
    "本结果为技术证据检索输出，反映相似度与几何一致性等客观指标，"
    "不构成法律意见；是否构成侵权以权利人主张及法务判断为准。"
)

_ORDER = {"high": 3, "manual": 2, "mid": 2, "low": 1}


def persist_evidences(results: List[RetrievalResult]) -> int:
    """evidence 落库（每列可落 CSV —— "低风险也必须出证据"的 DB 级保证）。"""
    s = NoFilterSession()
    n = 0
    try:
        for res in results:
            for ev in res.hits:
                s.add(EvidenceORM(
                    evidence_id=ev.evidence_id, element_id=ev.element_id, source_url=ev.source_url,
                    domain=ev.domain, domain_type=ev.domain_type, sim_global=ev.sim_global,
                    geo_inlier_ratio=ev.geo_inlier_ratio, feat_matches=ev.feat_matches,
                    watermark_hit=ev.watermark_hit, exif_hit=ev.exif_hit,
                    final_score=ev.final_score, risk_level=ev.risk_level,
                    rationale=ev.rationale, trace=ev.trace,
                    candidate_brand=ev.candidate_brand,
                ))
                n += 1
        s.commit()
    except Exception as exc:
        s.rollback()
        logger.error("evidence 落库失败：%s", exc)
    finally:
        s.close()
    logger.info("证据链落库 %d 条", n)
    return n


def grade_element(res: RetrievalResult) -> str:
    """元素级定级：取最高分证据的级别（几何不达标的候选已在 classify_risk 里压到 low）。"""
    if not res.hits:
        return "low"
    if res.escalated_to_human:
        return "manual"
    best = max(res.hits, key=lambda e: e.final_score)
    return best.risk_level


def combine_asset(results: List[RetrievalResult]) -> Dict[str, object]:
    """素材级组合推理（硬规则：任一元素高 ⇒ 整图高，不做平均）。"""
    levels = [grade_element(r) for r in results]
    counts = Counter(levels)
    if counts.get("high"):
        asset_level = "high"
        why = f"{counts['high']} 个元素命中高风险（任一高风险 ⇒ 整图高风险，法务口径）"
    elif counts.get("manual"):
        asset_level = "manual"
        why = f"{counts['manual']} 个元素转人工复核（Agent 预算/超时降级，不硬撑出结论）"
    elif counts.get("mid"):
        asset_level = "mid"
        why = f"{counts['mid']} 个元素处于中风险/灰色带"
    else:
        asset_level = "low"
        why = "全部元素证据强度低于阈值"
    return {"risk_level": asset_level, "element_levels": counts, "rationale": why,
            "compare_total": sum(r.compare_count for r in results),
            "disclaimer": DISCLAIMER}


def write_asset_risk(asset_id: str, level: str) -> None:
    s = NoFilterSession()
    try:
        a = s.get(Asset, asset_id)
        if a:
            a.risk_level = level
            s.commit()
    except Exception:
        s.rollback()
    finally:
        s.close()


def thresholds_snapshot() -> Dict[str, float]:
    """当前生效阈值（含 RL 分桶后的类别阈值），答辩时"阈值怎么来的"有实据。"""
    from app.rl.bandit import threshold_learner

    learner = threshold_learner()
    return {"global_high": RISK_HIGH_TH, "global_mid": RISK_MID_TH,
            "by_category": {c: learner.threshold(c) for c in ("背景图", "人物", "商品", "标识", "水印文字")}}
