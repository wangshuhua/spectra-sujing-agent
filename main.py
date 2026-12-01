# -*- coding: utf-8 -*-
"""素镜 SPECTRA · 素材版权风险反查智能体 —— 服务入口。

结构照参考工程 secai_hr_manager_agent：configure_logging → FastAPI(root_path)
→ CORS → include_router → startup 钩子 → uvicorn。

与本工程的三处刻意差异
--------------------
1. **不接 Nacos**：现网服务发现走 Nacos，但骨架阶段把它写进启动路径会让
   "本地起服务"依赖一个不必要的注册中心。要接时看 docs/部署形态.md §9。
2. **启动期自检会大声说话**：`assert_dim_contract()` + 模型 stub 状态 +
   `mock_mode()` 全量打印。目的是让人第一眼就知道"现在跑的结果有多少是真的"，
   避免拿 mock 出来的分数当真实指标对外讲（R10 措辞纪律）。
3. **注册表落库放在 startup**：model_ver 是向量指纹的 model_ver 来源，
   缺失时 embed 会退回默认版本串 —— 那种"能跑但版本串不对"最难查，
   所以宁可启动时就把它刷好。
"""
from logger import configure_logging

import logging
import sys

import uvicorn
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from api.envelope import fail_response
from api.health import router as HealthRouter          # 健康检查 + 依赖水位
from api.batch.router import router as BatchRouter      # L1 批次：ZIP → 端到端
from api.decompose.router import router as DecomposeRouter   # L2 元素与人工修正
from api.retrieval.router import router as RetrievalRouter   # L3 检索与证据
from api.graph.router import router as GraphRouter            # 知识图谱与推理
from api.risk.router import router as RiskRouter              # L4 定级 / L5 导出
from api.review.router import router as ReviewRouter          # 复核 → 判例 → RL
from api.agent.router import router as AgentRouter            # Agent 工具箱与引擎
from api.mineru.router import router as MineruRouter          # MinerU 兼容层（R6）
from api.ui.router import router as UIRouter                  # 演示 UI（只读 BFF + 静态页）

# =====================================================================
# 后续新增业务模块在此注册：
#   from api.xxx.router import router as XxxRouter
#   app.include_router(XxxRouter)
# =====================================================================

sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")

configure_logging(log_file="spectra_sujing_agent.log")

from config import (APP_ENV, GRAPH_BACKEND, ROOT_PATH, SERVICE_NAME,   # noqa: E402
                    SERVICE_PORT, VECTOR_BACKEND, hermes_enabled,
                    mock_mode, resolve_engine)

app = FastAPI(
    title=SERVICE_NAME,
    version="0.1.0-skeleton",
    root_path=ROOT_PATH,
    description="素镜 SPECTRA：广告素材细粒度元素分解 → 图谱化存储 → 混合检索取证 → 三级风险定级",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

for _router in (HealthRouter, BatchRouter, DecomposeRouter, RetrievalRouter,
                GraphRouter, RiskRouter, ReviewRouter, AgentRouter, MineruRouter, UIRouter):
    app.include_router(_router)


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    """入参校验失败也回全站统一外壳（isSuccess/errorMessage）。

    FastAPI 默认的 422 `detail` 结构前端要单独处理，且与 api.envelope 的
    失败语义（"没做完"）不是同一件事。统一成一种，前端只写一处错误分支。
    """
    msgs = []
    for e in exc.errors():
        loc = [str(x) for x in e.get("loc", ()) if x not in ("body", "query")]
        msg = e.get("msg", "")
        if e.get("type") == "missing" and loc:
            msg = f"{loc[-1]} 不能为空"
        msgs.append(msg)
    logging.warning("入参校验失败 %s %s：%s", request.method, request.url.path, msgs)
    return JSONResponse(status_code=422,
                        content=fail_response("；".join(msgs) or "入参不合法", stage="guard"))


@app.exception_handler(StarletteHTTPException)
async def http_exception_handler(request: Request, exc: StarletteHTTPException):
    """路由/方法层面的 4xx 也走统一外壳。

    405（路径写错前缀）与 404 若回 FastAPI 默认的 `{"detail": ...}`，
    前端按 `isSuccess` 取值会拿到 undefined —— 于是"接口没调对"被当成
    "接口调对了但没数据"。这类错必须显式化（与 api.envelope 的失败语义一致）。
    """
    return JSONResponse(status_code=exc.status_code,
                        content=fail_response(str(exc.detail), stage="guard"))


@app.on_event("startup")
async def startup_event():
    logging.info("=== %s 启动 env=%s root_path=%s port=%s ===",
                 SERVICE_NAME, APP_ENV, ROOT_PATH, SERVICE_PORT)
    # ① 维度契约自检（R8）：三个 collection 必须同为 1024 / COSINE，漂移即抛
    try:
        from core.models.registry import assert_dim_contract

        assert_dim_contract()
        logging.info("维度契约自检通过：dim=%s backend=%s graph=%s",
                     __import__("config").VECTOR_DIM, VECTOR_BACKEND, GRAPH_BACKEND)
    except Exception as exc:      # noqa: BLE001
        logging.error("维度契约自检失败（必须修完才能对外报指标）：%s", exc)
        raise

    # ② 建表（PG 不可达时 database.py 已降级 SQLite，这里不会炸）
    try:
        from database import init_db

        init_db()
    except Exception:
        logging.exception("建表失败（检查 DB_URL / PG_* 配置）")

    # ③ 模型注册表落库（model_ver）
    try:
        from app.embed.service import ensure_model_registry

        ensure_model_registry()
    except Exception:
        logging.exception("model_ver 注册失败（向量指纹会缺 model_ver 标记）")

    # ④ 如实上报当前有多少东西是真的
    mm = mock_mode()
    fake = [k for k, v in mm.items() if not v]
    logging.info("依赖水位：%s", "全部为真实后端" if not fake else f"以下能力尚未接真实后端 → {fake}")
    logging.info("Agent 引擎实际生效：%s（hermes_enabled=%s）", resolve_engine(), hermes_enabled())
    if mm["models_real"] is False:
        logging.warning("多模态模型当前为**伪代码实现**（MODELS_STUB=true）："
                        "链路/契约/维度真实生效，分数与耗时不代表真实模型效果")


@app.on_event("shutdown")
async def shutdown_event():
    try:
        from core.storage import neo4j_gateway

        neo4j_gateway().close()
    except Exception:
        pass
    logging.info("Application shutdown event triggered")


if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=SERVICE_PORT, reload=False)
