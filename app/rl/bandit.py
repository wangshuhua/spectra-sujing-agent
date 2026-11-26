"""强化学习落地（§7）—— **Bandit + 在线阈值，不是训模型**。

三句不可删改的边界（写进代码 docstring，防止有人在答辩时说漏）：
  ① 不训练基础视觉模型（分割/特征/反查全用现成开源权重）；
  ② 不宣称端到端 RL 训练（当前是 Bandit 式预算分配 + 阈值在线更新，数据攒够再升级序列决策）；
  ③ 奖励信号来自**人工复核**（review 表），这是唯一可信 ground truth。

为什么克制是对的：赛题 3 分钟时间盒 + 无 GPU 保证的场景下，训 RL 策略做不出可复现结果；
而"把算力花在真正拿不准的地方"这条主张现场能演示、能出数。
"""
from __future__ import annotations

import logging
import math
import threading
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

from sqlalchemy import select

from config import RL_ALPHA, RL_BACKEND, RL_THRESHOLD_CLIP, RL_THRESHOLD_LR, RISK_HIGH_TH
from core.contracts import ElementLayer, Evidence
from database import NoFilterSession
from model import Review
from utils import clamp

logger = logging.getLogger(__name__)


# =========================================================================
# ① 预算门控：LinUCB / Thompson，决定"是否追加一轮补搜"
# =========================================================================
class BudgetBandit:
    """上下文 Bandit。arm ∈ {stop, spend_round}；特征 = 元素类别+相似度+几何一致率+历史命中率。"""

    DIM = 6

    def __init__(self, alpha: float = RL_ALPHA, backend: str = RL_BACKEND) -> None:
        self.alpha = alpha
        self.backend = backend
        self._lock = threading.Lock()
        # 每个 arm 维护 A=I, A_inv=I, b=0（LinUCB 标准初始化）
        self._A_inv: Dict[str, List[List[float]]] = defaultdict(lambda: _eye(self.DIM))
        self._b: Dict[str, List[float]] = defaultdict(lambda: [0.0] * self.DIM)
        self._rewards: Dict[str, List[float]] = defaultdict(list)

    def features(self, layer: ElementLayer, best: Optional[Evidence], round_no: int) -> List[float]:
        cat = _cat_index(layer.category)
        sim = best.sim_global if best else 0.0
        geo = best.geo_inlier_ratio if best else 0.0
        hist = self.historical_hit_rate(layer.category)
        return [1.0, cat, sim, geo, hist, round_no / max(1, round_no)]

    def ucb(self, arm: str, x: List[float]) -> Tuple[float, float]:
        with self._lock:
            A_inv, b = self._A_inv[arm], self._b[arm]
        Ax = _mat_vec(A_inv, x)
        mean = _dot(x, b)
        var = math.sqrt(max(0.0, _dot(x, Ax)))
        return mean + self.alpha * var, mean

    def should_spend_round(self, layer: ElementLayer, best: Optional[Evidence], round_no: int) -> bool:
        """预算门控主入口（被 orchestrator 每轮调用）。首轮总是允许（探索）。"""
        if round_no <= 1:
            return True
        x = self.features(layer, best, round_no)
        u_spend, m_spend = self.ucb("spend", x)
        u_stop, m_stop = self.ucb("stop", x)
        if self.backend == "thompson":
            u_spend = _sample_beta(m_spend + 0.5, 1.0)
            u_stop = _sample_beta(m_stop + 0.5, 1.0)
        decision = u_spend > u_stop
        logger.debug("[bandit] round=%d spend=%.4f stop=%.4f → %s",
                     round_no, u_spend, u_stop, "追加补搜" if decision else "停止")
        return decision

    def observe(self, layer: ElementLayer, best: Optional[Evidence], round_no: int,
                spent: bool, reward: float) -> None:
        """一步更新。reward 来自 review（+1 改判后确认有效 / -1 白花一轮）。"""
        arm = "spend" if spent else "stop"
        x = self.features(layer, best, round_no)
        with self._lock:
            A_inv = self._A_inv[arm]
            Ax = _mat_vec(A_inv, x)
            denom = 1.0 + _dot(x, Ax)
            # Sherman–Morrison 秩一更新
            for i in range(self.DIM):
                for j in range(self.DIM):
                    A_inv[i][j] -= Ax[i] * Ax[j] / denom
            self._b[arm] = [bi + reward * xi for bi, xi in zip(self._b[arm], x)]
            self._rewards[layer.category].append(reward)

    def historical_hit_rate(self, category: str) -> float:
        with self._lock:
            rs = self._rewards.get(category, [])
        return (sum(1 for r in rs if r > 0) / len(rs)) if rs else 0.5

    def snapshot(self) -> Dict[str, object]:
        return {"backend": self.backend, "alpha": self.alpha, "dim": self.DIM,
                "arms": sorted(self._rewards.keys()) or ["spend", "stop"],
                "categories_observed": {k: len(v) for k, v in self._rewards.items()}}


# =========================================================================
# ② 阈值自学习：按元素类别分桶在线微调（冷启动 0.85 偏保守，宁可多报）
# =========================================================================
class ThresholdLearner:
    def __init__(self, prior: float = RISK_HIGH_TH) -> None:
        self.prior = prior
        self._lock = threading.Lock()
        self._by_category: Dict[str, float] = {}
        self._posterior: Dict[str, Tuple[float, float]] = {}   # (alpha, beta) of Beta 后验

    def threshold(self, category: str) -> float:
        with self._lock:
            return self._by_category.get(category, self.prior)

    def update_from_review(self, category: str, action: str, apply_once: bool = True) -> float:
        """法务改判 = 唯一可信奖励源。

        false_positive（误报）→ 阈值该往上抬（少报一点）；
        missed（漏报）        → 阈值该往下压（多报一点，符合"宁可多报"取向）。
        """
        delta = {"false_positive": +RL_THRESHOLD_LR,   # 误报 → 阈值上抬（少报）
                 "missed": -RL_THRESHOLD_LR,           # 漏报 → 阈值下压（多报，符合"宁可多报"）
                 "confirm": 0.0}.get(action, 0.0)
        post = {"false_positive": (1.0, 0.0), "missed": (0.0, 1.0), "confirm": (0.5, 0.5)}.get(action, (0.0, 0.0))
        with self._lock:
            cur = self._by_category.get(category, self.prior)
            a, b = self._posterior.get(category, (1.0, 1.0))
            a, b = a + post[0], b + post[1]
            self._posterior[category] = (a, b)
            if apply_once and delta:
                cur = clamp(cur + delta, *RL_THRESHOLD_CLIP)
                self._by_category[category] = cur
                logger.info("[threshold] 类别 %s 阈值 → %.3f（action=%s，apply_once）", category, cur, action)
            new = cur
        if not apply_once:
            logger.debug("[threshold] 历史回放 category=%s action=%s（仅更新后验）", category, action)
        return new

    def snapshot(self) -> Dict[str, object]:
        """阈值 + Beta 后验一起回：只回阈值看不出"学了多久"（后验样本量 = α+β）。"""
        with self._lock:
            return {"prior": self.prior, "clip": list(RL_THRESHOLD_CLIP),
                    "threshold_by_category": {k: round(v, 4) for k, v in self._by_category.items()},
                    "posterior_by_category": {k: [round(a, 3), round(b, 3)]
                                              for k, (a, b) in self._posterior.items()}}


# =========================================================================
# ③ 复核反馈闭环
# =========================================================================
_bandit = BudgetBandit()
_learner = ThresholdLearner()


def budget_gate() -> BudgetBandit:
    return _bandit


def threshold_learner() -> ThresholdLearner:
    return _learner


def absorb_reviews(limit: int = 500) -> Dict[str, int]:
    """把 review 表回流进 Bandit 与阈值（定时任务或复核提交时调用）。"""
    s = NoFilterSession()
    n_thr = n_bandit = 0
    try:
        rows = s.scalars(select(Review).order_by(Review.at.desc()).limit(limit)).all()
        for r in rows:
            if r.category:
                threshold_learner().update_from_review(r.category, r.action, apply_once=False)
                n_thr += 1
            reward = {"confirm": 1.0, "false_positive": -1.0, "missed": -0.5}.get(r.action, 0.0)
            _bandit._rewards[r.category or "_"].append(reward)   # noqa: SLF001 冷启动直接喂历史
            n_bandit += 1
    finally:
        s.close()
    logger.info("review 回流：阈值更新 %d 条 / bandit 观测 %d 条", n_thr, n_bandit)
    return {"threshold_updates": n_thr, "bandit_observations": n_bandit}


# ---------------------------------------------------------------------------
def _cat_index(category: str) -> float:
    order = ["背景图", "人物", "商品", "标识", "水印文字"]
    return float(order.index(category) + 1) if category in order else 0.0


def _eye(n: int) -> List[List[float]]:
    return [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]


def _mat_vec(m: List[List[float]], v: List[float]) -> List[float]:
    return [sum(m[i][j] * v[j] for j in range(len(v))) for i in range(len(m))]


def _dot(a: List[float], b: List[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def _sample_beta(mean_logit: float, _scale: float = 1.0) -> float:
    """Thompson 采样的确定性近似（避免为演示引入 scipy 依赖）。"""
    import random

    return random.betavariate(1.0 + max(0.0, mean_logit), 1.0 + max(0.0, -mean_logit))
