"""并发队列（§9）：状态权威在 PG `build_queue`，Redis 只当就绪指针，默认 6 并发。

照现网 `t_build_queue` 的**原子抢占**语义（这块是现网调通过的东西，直接抄）：
    queued → submitting 用一条 UPDATE ... WHERE state='queued' 原子抢占，
    抢不到（rowcount=0）就换下一条；worker 崩溃导致 `submitting` 卡住 →
    超过 lease 判定为 `unknown` 且 **不自动重试**（重试语义交给上层，避免重复烧算力/重复入库）。

Redis 不可用 → 就绪指针退化为直查 PG（慢一点但正确），启动时告警。
"""
from __future__ import annotations

import logging
import socket
import threading
import time
from datetime import datetime, timedelta
from typing import Callable, Dict, List, Optional

from sqlalchemy import select, update

from config import (
    BUILD_CONCURRENCY,
    BUILD_LEASE_SECONDS,
    BUILD_STALE_SECONDS,
    REDIS_PREFIX,
    REDIS_URL,
)
from database import NoFilterSession
from model import BuildQueue
from utils import generate_id

logger = logging.getLogger(__name__)

_WORKER_ID = f"{socket.gethostname()}:{threading.get_ident()}:{generate_id('')[:8]}"


class RedisPointer:
    """就绪指针（只存待办 id，不做状态权威）。"""

    def __init__(self) -> None:
        self._client = None
        if REDIS_URL:
            try:
                import redis

                self._client = redis.Redis.from_url(REDIS_URL, decode_responses=True)
                self._client.ping()
                logger.info("Redis 就绪指针已连接：%s prefix=%s", REDIS_URL, REDIS_PREFIX)
            except Exception as exc:
                logger.warning("Redis 不可用(%s) → 就绪指针退化为直查 PG（正确但较慢）", exc)
        else:
            logger.info("REDIS_URL 未配置 → 就绪指针直查 PG")

    def push(self, task_id: str) -> None:
        if self._client:
            try:
                self._client.rpush(f"{REDIS_PREFIX}:ready", task_id)
            except Exception as exc:
                logger.debug("Redis push 失败：%s", exc)

    def pop(self, timeout: float = 1.0) -> Optional[str]:
        if self._client:
            try:
                item = self._client.blpop(f"{REDIS_PREFIX}:ready", timeout=int(timeout) or 1)
                return item[1] if item else None
            except Exception as exc:
                logger.debug("Redis pop 失败：%s", exc)
        return None

    def length(self) -> int:
        if self._client:
            try:
                return int(self._client.llen(f"{REDIS_PREFIX}:ready"))
            except Exception:
                return -1
        return -1


_pointer = RedisPointer()


def enqueue(batch_id: str, asset_ids: List[str], stage: str = "decompose") -> List[str]:
    task_ids: List[str] = []
    s = NoFilterSession()
    try:
        for asset_id in asset_ids:
            task_id = generate_id("q_")
            task_ids.append(task_id)
            s.add(BuildQueue(task_id=task_id, batch_id=batch_id, asset_id=asset_id,
                             stage=stage, state="queued"))
        s.commit()
    finally:
        s.close()
    for t in task_ids:
        _pointer.push(t)
    logger.info("入队 %d 个任务（stage=%s，并发上限 %d）", len(task_ids), stage, BUILD_CONCURRENCY)
    return task_ids


def claim_one(stage: str = "") -> Optional[dict]:
    """原子抢占：queued → submitting（抢不到返回 None）。"""
    s = NoFilterSession()
    try:
        stmt = select(BuildQueue).where(BuildQueue.state == "queued").limit(5)
        if stage:
            stmt = stmt.where(BuildQueue.stage == stage)
        for cand in s.scalars(stmt).all():
            now = datetime.now()
            res = s.execute(
                update(BuildQueue)
                .where(BuildQueue.task_id == cand.task_id, BuildQueue.state == "queued")
                .values(state="submitting", worker=_WORKER_ID, lease_until=now + timedelta(seconds=BUILD_LEASE_SECONDS),
                        attempts=cand.attempts + 1, update_time=now)
            )
            if res.rowcount == 1:
                s.commit()
                return {"task_id": cand.task_id, "batch_id": cand.batch_id,
                        "asset_id": cand.asset_id, "stage": cand.stage}
            s.rollback()
        return None
    finally:
        s.close()


def mark_done(task_id: str) -> None:
    _set_state(task_id, "done")


def mark_failed(task_id: str, error: str) -> None:
    _set_state(task_id, "unknown", error=error)     # 不自动重试：交上层判定


def _set_state(task_id: str, state: str, error: str = "") -> None:
    s = NoFilterSession()
    try:
        s.execute(update(BuildQueue).where(BuildQueue.task_id == task_id)
                  .values(state=state, error=error, update_time=datetime.now()))
        s.commit()
    except Exception:
        s.rollback()
    finally:
        s.close()


def reap_stale() -> int:
    """lease 过期 / `submitting` 卡死 → 判 unknown（**不自动重试**，§8 层间契约）。"""
    cutoff = datetime.now() - timedelta(seconds=BUILD_STALE_SECONDS)
    s = NoFilterSession()
    try:
        res = s.execute(
            update(BuildQueue)
            .where(BuildQueue.state == "submitting",
                   (BuildQueue.lease_until < datetime.now()) | (BuildQueue.update_time < cutoff))
            .values(state="unknown", error="lease 过期/submitting 卡住 → 判 unknown（不自动重试）",
                    update_time=datetime.now())
        )
        s.commit()
        if res.rowcount:
            logger.warning("回收卡死任务 %d 个（判 unknown，不自动重试）", res.rowcount)
        return int(res.rowcount or 0)
    except Exception:
        s.rollback()
        return 0
    finally:
        s.close()


def run_pipeline(batch_id: str, asset_ids: List[str], handler: Callable[[dict], None],
                 concurrency: int = BUILD_CONCURRENCY, drain: bool = True) -> Dict[str, int]:
    """线程池消费（6 并发默认）。handler 收到 claim 的 task dict。

    批量 SLA 护栏：50 张 ≤3min（§4.2）。超 SLA 只告警 + 记录，不牺牲正确性。
    """
    stats = {"done": 0, "failed": 0, "unknown": 0}
    sla_deadline = time.time() + 180.0
    stop = threading.Event()

    def worker() -> None:
        while not stop.is_set():
            task = claim_one()
            if task is None:
                if not drain:
                    return
                time.sleep(0.3)
                if _pointer.length() == 0 and not _has_queued(batch_id):
                    return
                continue
            try:
                handler(task)
                mark_done(task["task_id"])
                stats["done"] += 1
            except Exception as exc:
                mark_failed(task["task_id"], str(exc)[:400])
                stats["failed"] += 1
                logger.exception("任务失败 %s：%s", task["task_id"], exc)
            if time.time() > sla_deadline:
                logger.warning("批量 SLA（50 张 ≤3min）已超时：stats=%s —— 实测耗时以压测报告为准（R10）", stats)

    threads = [threading.Thread(target=worker, name=f"sjq-{i}", daemon=True) for i in range(concurrency)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    stats["unknown"] = reap_stale()
    logger.info("队列消费结束 batch=%s %s", batch_id, stats)
    return stats


def _has_queued(batch_id: str) -> bool:
    s = NoFilterSession()
    try:
        return bool(s.scalars(select(BuildQueue).where(
            BuildQueue.batch_id == batch_id, BuildQueue.state == "queued").limit(1)).first())
    finally:
        s.close()


def status(batch_id: str = "") -> Dict[str, int]:
    from collections import Counter

    s = NoFilterSession()
    try:
        stmt = select(BuildQueue)
        if batch_id:
            stmt = stmt.where(BuildQueue.batch_id == batch_id)
        return dict(Counter(r.state for r in s.scalars(stmt).all()))
    finally:
        s.close()
