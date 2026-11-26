"""通用工具：ID / sha256 / MinIO key 规则 / 归一化 / 耗时装饰器 / RRF。"""
from __future__ import annotations

import hashlib
import logging
import time
import traceback
import uuid
from typing import Any, Dict, Iterable, List, Sequence, Tuple

from fastapi.responses import JSONResponse

logger = logging.getLogger(__name__)


def return_error(error_message: str) -> JSONResponse:
    return JSONResponse({"success": False, "type": "error", "error": error_message})


def generate_id(prefix: str = "") -> str:
    try:
        raw = str(uuid.uuid4())
        return f"{prefix}{raw}" if prefix else raw
    except Exception:  # pragma: no cover
        logger.error("Error generating ID:\n%s", traceback.format_exc())
        return None


def new_run_id() -> str:
    """一次端到端跑的标识，进 agent_trace / 图谱溯源字段（kg_run_id）。"""
    return generate_id("run_")


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def object_key(digest: str, filename: str = "") -> str:
    """MinIO key 规则（§5.1）：sha256 前 2 位分片 + 内容哈希 → 幂等去重。

    例：`a3/a3f9...c1/原图_0001.jpg`
    """
    shard = digest[:2]
    tail = filename or "blob"
    return f"{shard}/{digest}/{tail}"


def element_object_key(batch_id: str, element_id: str, kind: str) -> str:
    """元素产物 key（§5.1）：{batch_id}/{element_id}/rgba.png|mask.png"""
    return f"{batch_id}/{element_id}/{kind}"


def l2_normalize(vec: Sequence[float]) -> List[float]:
    import numpy as np

    arr = np.asarray(vec, dtype="float32")
    norm = float(np.linalg.norm(arr))
    if norm == 0.0:
        return arr.tolist()
    return (arr / norm).tolist()


def normalization(query_results: Dict[str, Any]) -> List[float]:
    """Milvus L2 距离 → [0,1] 相似度（沿用参考工程口径）。

    注意：本项目向量度量锁 COSINE（§5.2），COSINE 下 distance 本身就是相似度，
    不要过这个函数——保留它只为兼容历史 L2 集合。
    """
    distances = query_results["distances"][0]
    return [1 - (d / 2) for d in distances]


def rrf_fuse(rankings: Sequence[Sequence[str]], k: int = 60) -> List[Tuple[str, float]]:
    """Reciprocal Rank Fusion（§6：词账与向量账/双塔召回的融合，k=60）。

    rankings: 每一路的有序 id 列表（第 1 名 index=0 → rank=1）。
    返回按融合分降序的 (id, score)。
    """
    scores: Dict[str, float] = {}
    for one_rank in rankings:
        for rank, item_id in enumerate(one_rank, start=1):
            scores[item_id] = scores.get(item_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda kv: kv[1], reverse=True)


def calculate_runtime(func):
    def wrapper(*args, **kwargs):
        start = time.time()
        result = func(*args, **kwargs)
        logger.info("函数 %s 运行时间: %.6f 秒", func.__name__, time.time() - start)
        return result

    return wrapper


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def safe_json(obj: Any) -> str:
    import json

    try:
        return json.dumps(obj, ensure_ascii=False, default=str)
    except Exception:
        return "{}"


def dedupe_keep_order(items: Iterable[str]) -> List[str]:
    seen = set()
    out: List[str] = []
    for it in items:
        if it not in seen:
            seen.add(it)
            out.append(it)
    return out
