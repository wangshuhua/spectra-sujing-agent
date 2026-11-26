"""像素账 · MinIO 对象存储客户端（§5.1）。

未配 `MINIO_ENDPOINT` → 落本地目录 mock（`files/minio_mock/<bucket>/<key>`），
接口完全一致，业务侧无感。**mock 也真写文件**，这样元素 RGBA/mask 有可打开的产物，
演示与冒烟都能"看到东西"，而不是返回一个假 URL。

纪律：
- key = sha256 前 2 位分片 + 内容哈希（`utils.object_key`）→ 幂等去重。
- 向量绝不进对象存储元数据（§5.1 明令的"两头不讨好"第一种）。
- `sj-crops` 7 天 GC（`prune_crops()`，由调度任务调用）。
"""
from __future__ import annotations

import logging
import os
import shutil
import time
from pathlib import Path
from typing import Dict, List, Optional

from config import (
    CROPS_TTL_DAYS,
    MINIO_ACCESS_KEY,
    MINIO_BUCKET_CROPS,
    MINIO_BUCKET_ELEMENTS,
    MINIO_BUCKET_ORIGINALS,
    MINIO_BUCKET_REPORTS,
    MINIO_ENDPOINT,
    MINIO_MOCK_DIR,
    MINIO_SECRET_KEY,
    MINIO_SECURE,
)
from utils import object_key, sha256_bytes

logger = logging.getLogger(__name__)

_BUCKETS = (
    MINIO_BUCKET_ORIGINALS,
    MINIO_BUCKET_ELEMENTS,
    MINIO_BUCKET_CROPS,
    MINIO_BUCKET_REPORTS,
)


class MinioGateway:
    def __init__(self) -> None:
        self.enabled = bool(MINIO_ENDPOINT and MINIO_ACCESS_KEY)
        self._client = None
        self.mock_root = Path(MINIO_MOCK_DIR)
        if self.enabled:
            try:
                from minio import Minio

                self._client = Minio(
                    MINIO_ENDPOINT,
                    access_key=MINIO_ACCESS_KEY,
                    secret_key=MINIO_SECRET_KEY,
                    secure=MINIO_SECURE,
                )
                for bucket in _BUCKETS:
                    if not self._client.bucket_exists(bucket):
                        self._client.make_bucket(bucket)
                logger.info("MinIO 已连接：%s（桶：%s）", MINIO_ENDPOINT, ",".join(_BUCKETS))
            except Exception as exc:  # 连通性后议：失败即降级 mock，不阻塞启动
                logger.warning("MinIO 连接失败(%s) → 降级本地 mock：%s", exc, self.mock_root)
                self.enabled = False
                self._client = None
        if not self.enabled:
            self.mock_root.mkdir(parents=True, exist_ok=True)
            logger.info("像素账 = 本地 mock 模式（%s）", self.mock_root)

    # -- 写 --------------------------------------------------------------
    def put_bytes(self, bucket: str, key: str, payload: bytes, content_type: str = "application/octet-stream") -> str:
        if self._client is not None:
            from io import BytesIO

            self._client.put_object(
                bucket, key, BytesIO(payload), length=len(payload), content_type=content_type
            )
        else:
            target = self.mock_root / bucket / key
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(payload)
        return key

    def put_content(self, bucket: str, payload: bytes, filename: str, content_type: str = "") -> str:
        """内容寻址写入（幂等：同内容同 key，自动去重）。"""
        key = object_key(sha256_bytes(payload), filename)
        return self.put_bytes(bucket, key, payload, content_type or "application/octet-stream")

    def put_file(self, bucket: str, key: str, local_path: str, content_type: str = "image/png") -> str:
        with open(local_path, "rb") as f:
            return self.put_bytes(bucket, key, f.read(), content_type)

    # -- 读 --------------------------------------------------------------
    def get_bytes(self, bucket: str, key: str) -> Optional[bytes]:
        if self._client is not None:
            try:
                resp = self._client.get_object(bucket, key)
                try:
                    return resp.read()
                finally:
                    resp.close()
                    resp.release_conn()
            except Exception as exc:
                logger.warning("MinIO 读取失败 %s/%s: %s", bucket, key, exc)
                return None
        target = self.mock_root / bucket / key
        return target.read_bytes() if target.exists() else None

    def local_path(self, bucket: str, key: str) -> Optional[str]:
        """mock 模式下给本地可读路径（真实 MinIO 需先下载到临时文件）。"""
        if self._client is None:
            target = self.mock_root / bucket / key
            return str(target) if target.exists() else None
        tmp = self.mock_root / "_download" / bucket / key
        payload = self.get_bytes(bucket, key)
        if payload is None:
            return None
        tmp.parent.mkdir(parents=True, exist_ok=True)
        tmp.write_bytes(payload)
        return str(tmp)

    def presign_get(self, bucket: str, key: str, expires_seconds: int = 3600) -> str:
        if self._client is not None:
            from datetime import timedelta

            try:
                return self._client.presigned_get_object(bucket, key, timedelta(seconds=expires_seconds))
            except Exception as exc:
                logger.warning("presign 失败(%s)，回退本地路径", exc)
        return str(self.mock_root / bucket / key)

    # -- 运维 ------------------------------------------------------------
    def prune_crops(self, ttl_days: int = CROPS_TTL_DAYS) -> int:
        """`sj-crops` 过期 GC（§5.1 生命周期）。真实 MinIO 走 bucket lifecycle，这里保底兜底。"""
        cutoff = time.time() - ttl_days * 86400
        removed = 0
        if self._client is None:
            root = self.mock_root / MINIO_BUCKET_CROPS
            if not root.exists():
                return 0
            for p in root.rglob("*"):
                if p.is_file() and p.stat().st_mtime < cutoff:
                    p.unlink()
                    removed += 1
        else:
            from datetime import datetime, timedelta, timezone

            before = datetime.now(timezone.utc) - timedelta(days=ttl_days)
            for obj in self._client.list_objects(MINIO_BUCKET_CROPS, recursive=True):
                if obj.last_modified and obj.last_modified < before:
                    self._client.remove_object(MINIO_BUCKET_CROPS, obj.object_name)
                    removed += 1
        if removed:
            logger.info("sj-crops GC：清理 %d 个过期重裁产物", removed)
        return removed

    def status(self) -> Dict[str, object]:
        return {"mode": "minio" if self.enabled else "local_mock", "endpoint": MINIO_ENDPOINT or str(self.mock_root)}


_gateway: Optional[MinioGateway] = None


def minio_gateway() -> MinioGateway:
    global _gateway
    if _gateway is None:
        _gateway = MinioGateway()
    return _gateway
