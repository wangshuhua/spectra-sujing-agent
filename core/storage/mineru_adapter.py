"""MinerU 4.0.5 薄适配层（R6）。

现网实测坑：RAGFlow 只会打 `POST /file_parse` 与 `/tasks`，
而 **MinerU 4 只有 `/v1/parse/jobs`**，其余路径全 404。
本模块提供两条已验证路线：
  方案 A（适配层）：对外暴露 `POST /file_parse`（api/mineru_compat_router），内部转调 /v1/parse/jobs；
  方案 B（前置解析）：解析在入库前一次性完成，主链路不依赖 MinerU（现网已跑通：502 页 4.4 分钟）。

★ 定位：MinerU 只服务"许可条款/合规说明文档"的解析，**不在素材反查关键路径上**；
  未配置 MINERU_BASE 时直接返回 stub，主链路零影响。
"""
from __future__ import annotations

import logging
import time
from typing import Optional

import httpx

from config import MINERU_API_KEY, MINERU_BASE, MINERU_COMPAT_PATH, MINERU_JOBS_PATH

logger = logging.getLogger(__name__)


class MineruAdapter:
    def __init__(self) -> None:
        self.enabled = bool(MINERU_BASE)
        if not self.enabled:
            logger.info("MinerU 未配置（MINERU_BASE 空）→ 文档解析能力关闭，主链路不受影响")

    def _headers(self) -> dict:
        return {"Authorization": f"Bearer {MINERU_API_KEY}"} if MINERU_API_KEY else {}

    # -- MinerU 原生协议 -------------------------------------------------
    def submit_job(self, file_path: str) -> Optional[str]:
        if not self.enabled:
            return None
        try:
            with open(file_path, "rb") as f:
                resp = httpx.post(
                    f"{MINERU_BASE}{MINERU_JOBS_PATH}",
                    headers=self._headers(),
                    files={"files": (file_path.split("/")[-1], f)},
                    data={"return_md": "true"},
                    timeout=120.0,
                )
            resp.raise_for_status()
            job_id = (resp.json() or {}).get("job_id") or (resp.json() or {}).get("data", {}).get("job_id")
            logger.info("MinerU 任务已提交：%s", job_id)
            return job_id
        except Exception as exc:
            logger.warning("MinerU 提交失败：%s", exc)
            return None

    def poll_job(self, job_id: str, total_timeout: float = 600.0, interval: float = 3.0) -> Optional[dict]:
        deadline = time.time() + total_timeout
        while time.time() < deadline:
            try:
                resp = httpx.get(f"{MINERU_BASE}{MINERU_JOBS_PATH}/{job_id}",
                                 headers=self._headers(), timeout=30.0)
                resp.raise_for_status()
                data = resp.json() or {}
                state = data.get("state") or data.get("status")
                if state in ("done", "finished", "success"):
                    return data
                if state in ("failed", "error"):
                    logger.warning("MinerU 任务失败：%s", data)
                    return None
            except Exception as exc:
                logger.warning("MinerU 轮询失败：%s", exc)
                return None
            time.sleep(interval)
        logger.warning("MinerU 任务 %s 轮询超时（%.0fs）", job_id, total_timeout)
        return None

    # -- RAGFlow 兼容形态（方案 A：薄适配层）-----------------------------
    def file_parse(self, file_path: str, wait: bool = True) -> dict:
        """把 RAGFlow 期望的 `{code, data:{text}}` 形状补齐（内部转调 /v1/parse/jobs）。"""
        if not self.enabled:
            return {"code": 0, "data": {"text": f"[stub] MinerU 未配置，跳过解析：{file_path}",
                                        "backend": "stub", "compat_path": MINERU_COMPAT_PATH}}
        job_id = self.submit_job(file_path)
        if not job_id:
            return {"code": 500, "data": {"text": "", "error": "mineru submit failed"}}
        result = self.poll_job(job_id) if wait else None
        md = ""
        if result:
            md = (result.get("data") or {}).get("markdown") or result.get("markdown") or ""
        return {"code": 0, "data": {"text": md, "job_id": job_id, "backend": "mineru-4.0.5",
                                    "compat_path": MINERU_COMPAT_PATH, "native_path": MINERU_JOBS_PATH}}

    def status(self) -> dict:
        return {"enabled": self.enabled, "base": MINERU_BASE,
                "native": MINERU_JOBS_PATH, "compat": MINERU_COMPAT_PATH}


_adapter: Optional[MineruAdapter] = None


def mineru_adapter() -> MineruAdapter:
    global _adapter
    if _adapter is None:
        _adapter = MineruAdapter()
    return _adapter
