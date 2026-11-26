# -*- coding: utf-8 -*-
"""api.mineru.router —— 方案 A：对外暴露 RAGFlow 认识的 `POST /file_parse`（R6）。

现网实测坑（R6）
--------------
RAGFlow 的知识库解析器只会打 `POST /file_parse` 与 `POST /tasks`；
MinerU 4.0.5 **只有 `/v1/parse/jobs`**，其余路径一律 404。
所以这层做的事很窄：把 `/file_parse` 的请求体翻译到 jobs 协议，再把结果
翻译回 RAGFlow 期望的形状。**解析能力本身仍在 MinerU，这里零算法。**

为什么保留 stub 分支
--------------------
MinerU 服务不在素材反查关键路径上（只服务许可条款/合规说明文档）。
未配置 MINERU_BASE 时必须**明确回未启用**并给出文档结构占位，
而不是抛 500 —— 否则 RAGFlow 侧表现为"知识库突然全红"，排查方向会跑偏。
"""
import logging
from typing import Optional

from fastapi import APIRouter, File, Form, UploadFile

from api.envelope import fail_response, ok_response, require
from config import MINERU_BASE, MINERU_COMPAT_PATH, MINERU_JOBS_PATH
from core.storage import mineru_adapter

logger = logging.getLogger(__name__)
router = APIRouter(tags=["MinerU 兼容层（文档解析）"])


@router.post(MINERU_COMPAT_PATH, summary="RAGFlow 兼容入口：/file_parse → /v1/parse/jobs")
async def file_parse(
    file: Optional[UploadFile] = File(default=None, description="待解析文档（pdf/docx…）"),
    filename: str = Form(default=""),
    return_md: bool = Form(default=True),
    wait: bool = Form(default=True),
):
    gw = mineru_adapter()
    if not gw.enabled:
        return ok_response({
            "backend": "stub", "enabled": False,
            "upstream": {"base": "", "native_path": MINERU_JOBS_PATH},
            "content_md": "", "info": {},
            "note": "MINERU_BASE 未配置：文档解析能力关闭（素材反查主链路不依赖它）",
        })
    if file is None:
        return require(False, "multipart 缺少 file 字段")
    import os
    import tempfile

    name = filename or os.path.basename(file.filename or "upload.bin")
    raw = await file.read()
    with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(name)[1]) as tmp:
        tmp.write(raw)
        path = tmp.name
    try:
        if not wait:
            job_id = gw.submit_job(path)
            if not job_id:
                return fail_response("MinerU 未返回 job_id", stage="parse")
            return ok_response({"backend": "mineru", "job_id": job_id, "state": "submitted"})
        result = gw.file_parse(path, wait=True)
    except Exception as exc:      # noqa: BLE001
        logger.exception("MinerU 解析失败 file=%s", name)
        return fail_response(f"解析失败：{exc}", stage="parse")
    return ok_response({"backend": "mineru", "filename": name,
                        "upstream": {"base": MINERU_BASE, "native_path": MINERU_JOBS_PATH},
                        "content_md": result.get("md_content") or result.get("content") or "",
                        "info": result.get("info") or {}})


@router.get("/file_parse/status", summary="MinerU 适配层状态")
async def file_parse_status():
    return ok_response({**mineru_adapter().status(),
                        "routes": {"compat": MINERU_COMPAT_PATH, "native": MINERU_JOBS_PATH}})
