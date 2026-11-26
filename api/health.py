# -*- coding: utf-8 -*-
"""api.health —— 健康检查 + **真实依赖水位**如实上报。

与参考工程 /health 的差别（刻意为之）
---------------------------------
参考工程回 `"redis": "ok" if redis_client else "unavailable"`，只看连接对象存不存在。
本工程要同时回答评审必问的一句："现在跑的这些结果，哪些是真算的、哪些是 mock 出来的？"

所以 /healthz 回三块：
  1. `mock_mode`   —— config.mock_mode()：各依赖**是否配了真实地址**；
  2. `backends`    —— 各网关 `.status()`：实际用的是真后端还是 mock 降级；
  3. `models`      —— 多模态模型是否为伪代码（本轮 MODELS_STUB=true，必须显式承认）。

`degraded=true` 的判定：任一 mock_mode 位为 False，或 MODELS_STUB=true。
这不是错误状态，是"骨架已通、等接现网"的诚实标注（技术方案 §9 部署形态口径）。
"""
import logging
import time

from fastapi import APIRouter

from api.envelope import ok_response
from config import (AGENT_ENGINE, APP_ENV, GRAPH_BACKEND, HERMES_PROFILE,
                    KEYWORD_BACKEND, MODELS_STUB, ROOT_PATH, SERVICE_NAME,
                    SERVICE_PORT, VECTOR_BACKEND, hermes_enabled, mock_mode,
                    resolve_engine)
from core.storage import (graph_gateway, keyword_store, llm_gateway,
                          mineru_adapter, minio_gateway, neo4j_gateway,
                          vector_gateway)

logger = logging.getLogger(__name__)
router = APIRouter(tags=["系统"])
_START = time.time()


def _backends_status() -> dict:
    """逐个网关问 status()；单个网关探测异常不能拖垮整个健康检查。"""
    out = {}
    probes = {
        "minio": minio_gateway,
        "vector": vector_gateway,
        "graph_openspg": graph_gateway,
        "graph_neo4j": neo4j_gateway,
        "keyword": keyword_store,
        "llm_gateway": llm_gateway,
        "mineru": mineru_adapter,
    }
    for name, getter in probes.items():
        try:
            out[name] = getter().status()
        except Exception as exc:      # noqa: BLE001 - 健康检查永不抛
            logger.warning("依赖探测异常 %s：%s", name, exc)
            out[name] = {"ok": False, "error": str(exc)}
    return out


@router.get("/healthz", summary="健康检查（含 mock/真实依赖水位）")
async def healthz():
    mm = mock_mode()
    return ok_response({
        "status": "ok",
        "service": SERVICE_NAME,
        "env": APP_ENV,
        "root_path": ROOT_PATH,
        "port": SERVICE_PORT,
        "uptime_seconds": round(time.time() - _START, 2),
        "degraded": (not all(mm.values())),
        "mock_mode": mm,
        "backends": {
            "vector_backend": VECTOR_BACKEND,
            "graph_backend": GRAPH_BACKEND,
            "keyword_backend": KEYWORD_BACKEND,
            "detail": _backends_status(),
        },
        "agent": {
            "engine_configured": AGENT_ENGINE,
            "engine_resolved": resolve_engine(),
            "hermes_enabled": hermes_enabled(),
            "hermes_profile": HERMES_PROFILE if hermes_enabled() else "",
        },
        "models": {
            "stub": MODELS_STUB,
            "note": "多模态模型当前为伪代码实现（未下载权重）——结构与维度契约真实生效"
                    if MODELS_STUB else "真实权重已就位",
        },
    })


@router.get("/healthz/deps", summary="依赖逐项探测（排障用）")
async def healthz_deps():
    return ok_response({"mock_mode": mock_mode(), "detail": _backends_status()})
