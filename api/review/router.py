# -*- coding: utf-8 -*-
"""api.review.router —— 复核工作台后端：改判 → 判例回写 → RL 回流。

接口
----
  V.1 POST /review                 单条改判
  V.2 POST /review/batch           批量改判（逐条独立，一条失败不影响其余）
  V.3 GET  /review                 改判历史（?element_id= / ?category=）
  V.4 GET  /review/rl              RL 内部状态快照（阈值分桶 + Bandit 决策分布）
  V.5 POST /review/rl/absorb       手动触发一次全量回流（历史 review 很多时用）

一次改判触发三件事（顺序固定，缺一不可）
----------------------------------------
  1. review 表落一行           —— RL 的唯一可信奖励源（§7）；
  2. 图谱写 Judgment 节点 + JUDGED_AS 边 —— 让"人怎么判的"成为可推理的判例（§5.3 第四条）；
  3. absorb_reviews 回流        —— 类别阈值在线更新 + Bandit 观测累积。

★ 为什么第 2 步不能省：只写 review 表 → 判例进不了图，
  "同类元素历史上法务怎么判"这条推理永远查不到东西，图谱退化成要素清单。
★ 为什么第 3 步默认开：阈值不回流 = 所谓"在线学习"只是文档措辞。
"""
import logging
from typing import Dict, List

from fastapi import APIRouter, Query
from sqlalchemy import select

from api.envelope import fail_response, ok_response, require
from api.review.schemas import ReviewBatchRequest, ReviewRequest
from contexts import ctx_update_by
from database import NoFilterSession
from model import Element, Review
from app.graph.writer import write_judgment
from app.rl.bandit import absorb_reviews, budget_gate, threshold_learner
from utils import generate_id

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/review", tags=["复核与强化学习回流"])

_ACTIONS = ("confirm", "false_positive", "missed")


@router.post("", summary="单条改判（confirm|false_positive|missed）")
async def submit_review(req: ReviewRequest):
    return _submit(req)


@router.post("/batch", summary="批量改判（逐条独立）")
async def submit_batch(req: ReviewBatchRequest):
    if not req.items:
        return require(False, "items 为空")
    done, failed = [], []
    for item in req.items:
        body = _submit(item)
        (done if body["isSuccess"] else failed).append(body["data"] if body["isSuccess"] else body["errorMessage"])
    return ok_response({"total": len(req.items), "ok": len(done), "failed": failed, "items": done})


def _submit(req: ReviewRequest) -> dict:
    if req.action not in _ACTIONS:
        return require(False, f"action 必须在 {_ACTIONS} 内，收到 {req.action}")
    reviewer = req.reviewer or ctx_update_by.get() or "unknown"

    s = NoFilterSession()
    try:
        e = s.get(Element, req.element_id)
        if e is None:
            return require(False, f"元素不存在：{req.element_id}")
        category = e.category
        batch_id = e.batch_id
        review_id = generate_id("rv_")
        s.add(Review(review_id=review_id, element_id=req.element_id, category=category,
                     action=req.action, reviewer=reviewer, note=req.note))
        s.commit()
    except Exception as exc:      # noqa: BLE001
        s.rollback()
        return fail_response(f"改判落库失败：{exc}", stage="review")
    finally:
        s.close()

    judgment_id = ""
    if req.write_graph:
        try:
            judgment_id = write_judgment(req.element_id, req.action, reviewer, req.note,
                                         batch_id=batch_id)
        except Exception as exc:      # noqa: BLE001
            # 判例写失败**不回滚 review**：奖励源已成立，图谱侧补偿重跑即可
            logger.exception("判例回写失败（review 已保留）element_id=%s", req.element_id)
            return ok_response({"review_id": review_id, "element_id": req.element_id,
                                "category": category, "action": req.action, "judgment_id": "",
                                "rl": {}, "threshold_after": threshold_learner().threshold(category),
                                "warning": f"review 已落库但判例回写失败，需补偿重跑：{exc}"})

    rl: Dict[str, int] = {}
    if req.absorb_rl:
        try:
            rl = absorb_reviews()
        except Exception as exc:      # noqa: BLE001
            logger.warning("RL 回流失败（不影响改判结果）：%s", exc)
            rl = {"error": 1}
    return ok_response({"review_id": review_id, "element_id": req.element_id,
                        "category": category, "action": req.action,
                        "judgment_id": judgment_id, "rl": rl,
                        "threshold_after": threshold_learner().threshold(category)})


@router.get("", summary="改判历史")
async def list_reviews(element_id: str = Query(default=""), category: str = Query(default=""),
                       action: str = Query(default=""), limit: int = Query(default=100, ge=1, le=1000)):
    s = NoFilterSession()
    try:
        stmt = select(Review).order_by(Review.at.desc()).limit(limit)
        rows = s.scalars(stmt).all()
        if element_id:
            rows = [r for r in rows if r.element_id == element_id]
        if category:
            rows = [r for r in rows if r.category == category]
        if action:
            rows = [r for r in rows if r.action == action]
        counts: Dict[str, int] = {}
        for r in rows:
            counts[r.action] = counts.get(r.action, 0) + 1
        return ok_response({
            "total": len(rows), "action_counts": counts,
            "items": [{"review_id": r.review_id, "element_id": r.element_id,
                       "category": r.category, "action": r.action, "reviewer": r.reviewer,
                       "note": r.note, "at": r.at.strftime("%Y-%m-%d %H:%M:%S") if r.at else ""}
                      for r in rows],
        })
    finally:
        s.close()


@router.get("/rl", summary="RL 状态快照（阈值分桶 + Bandit）")
async def rl_snapshot():
    return ok_response({
        "thresholds_by_category": threshold_learner().snapshot(),
        "budget_bandit": budget_gate().snapshot(),
        "boundary": "RL = Bandit 分配复核预算 + 分桶阈值在线更新 + review 回流；**不训练模型**（§7）",
    })


@router.post("/rl/absorb", summary="手动触发一次全量回流")
async def rl_absorb(limit: int = Query(default=500, ge=1, le=5000)):
    try:
        return ok_response(absorb_reviews(limit=limit))
    except Exception as exc:      # noqa: BLE001
        return fail_response(f"回流失败：{exc}", stage="rl")
