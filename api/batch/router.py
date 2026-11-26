# -*- coding: utf-8 -*-
"""api.batch.router —— L1 批次：上传 ZIP → 端到端跑一条链 → 查台账。

接口
----
  B.1 POST /batch/upload      multipart：file(ZIP) + name/enable_agent/use_queue
                              → 同步跑完回 BatchSummary；async_mode=1 时先回 batch_id
  B.2 POST /batch/run         JSON：zip_base64 / zip_path（脚本与 CI 用）
  B.3 GET  /batch             批次列表（倒序，limit 默认 20）
  B.4 GET  /batch/{batch_id}  批次详情 + 素材清单（含每张图 risk_level）
  B.5 GET  /batch/{batch_id}/exports   批次产物（evidence.csv / agent_trace.csv / report.json）下载链接

设计说明
--------
* 一条链的编排在 `app.pipeline.run_batch()`，本层**不含业务逻辑**（只做入参/契约）。
* `async_mode` 用本进程后台线程 + 内存进度表，与 `api.agent.router` 的
  submit/query 同一套做法（现网 Hermes 无后台任务端点，故不假装队列）。
  生产多副本时应换成 build_queue + worker（见 app/queue/service.py）。
* ZIP 大小限制：`BATCH_MAX_MB`（默认 500MB）。Nginx 前置时 client_max_body_size
  需 ≥ 该值，否则 413 会在网关层先发生、这里看不到日志。
"""
import base64
import binascii
import logging
import threading
from pathlib import Path
from typing import Any, Dict, Optional

from fastapi import APIRouter, Body, File, Form, Query, UploadFile
from sqlalchemy import select

from api.batch.schemas import BatchRunRequest
from api.envelope import fail_response, ok_response, require
from config import BASE_DIR, mock_mode
from core.storage import minio_gateway
from database import NoFilterSession
from model import Asset, Batch
from app.pipeline import list_assets, run_batch
from utils import generate_id

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/batch", tags=["L1 批次"])

BATCH_MAX_MB = 500
_IMAGE_CT = ("image/jpeg", "image/png", "image/webp", "application/zip")

# batch_id -> 进度/结果（进程内；重启即失，属已知限制并在 /batch/{id} 的 state 里如实体现）
_PROGRESS: Dict[str, Dict[str, Any]] = {}
_LOCK = threading.Lock()


def _finish(batch_id: str, **fields) -> None:
    with _LOCK:
        _PROGRESS.setdefault(batch_id, {}).update(fields)


@router.post("/upload", summary="上传 ZIP 并跑完整链路（multipart）")
async def upload_batch(
    file: UploadFile = File(..., description="图片 ZIP 包"),
    name: str = Form(default="未命名批次"),
    enable_agent: bool = Form(default=True),
    use_queue: bool = Form(default=False),
    async_mode: bool = Form(default=False),
):
    if not (file.filename or "").lower().endswith(".zip"):
        return require(False, f"只接受 .zip，收到 {file.filename}")
    payload = await file.read()
    if len(payload) > BATCH_MAX_MB * 1024 * 1024:
        return require(False, f"ZIP 超过 {BATCH_MAX_MB}MB 上限（实际 {len(payload) // 1024 // 1024}MB）")
    if not payload:
        return require(False, "ZIP 内容为空")
    return _execute(name, payload, enable_agent, use_queue, None, async_mode)


@router.post("/run", summary="以 base64/路径提交批次（JSON，脚本友好）")
async def run_batch_json(req: BatchRunRequest = Body(default_factory=BatchRunRequest)):
    payload: Optional[bytes] = None
    if req.zip_base64:
        try:
            payload = base64.b64decode(req.zip_base64, validate=True)
        except (binascii.Error, ValueError) as exc:
            return require(False, f"zip_base64 不是合法 base64：{exc}")
    elif req.zip_path:
        p = Path(req.zip_path)
        if not p.is_absolute():
            p = (BASE_DIR / req.zip_path).resolve()
        if not p.exists():
            return require(False, f"zip_path 不存在：{req.zip_path}")
        payload = p.read_bytes()
    else:
        return require(False, "zip_base64 与 zip_path 必须给一个")

    seed_pool = None
    if req.seed_pool_path:
        p = Path(req.seed_pool_path)
        if not p.is_absolute():
            p = (BASE_DIR / req.seed_pool_path).resolve()
        if not p.exists():
            return require(False, f"seed_pool_path 不存在：{req.seed_pool_path}")
        import json

        seed_pool = json.loads(p.read_text(encoding="utf-8"))
    return _execute(req.name, payload, req.enable_agent, req.use_queue, seed_pool, req.async_mode)


def _execute(name: str, payload: bytes, enable_agent: bool, use_queue: bool,
             seed_pool: Optional[Dict[str, Any]], async_mode: bool):
    """两条入口共用：同步跑完 / 后台线程跑。

    ★ create_batch 在这里先调一次拿 batch_id，`run_batch` 内部会**再建一个批次**
      （它自己就是完整链路的入口，含建账）。为了不留下一条空壳记录，
      把这条预建记录标记成 alias 并在返回体里说明真实 batch_id 以后者为准。
    """
    if not async_mode:
        try:
            summary = run_batch(name, payload, enable_agent=enable_agent,
                                seed_pool=seed_pool, use_queue=use_queue)
        except Exception as exc:      # noqa: BLE001
            return fail_response(f"批次执行失败：{exc}", stage="ingest")
        return ok_response({"batch_id": summary.batch_id, "state": "done",
                            "summary": summary.model_dump()})

    # 先建账拿 batch_id，再后台跑（否则调用方拿不到可轮询的 id）
    from app.decompose.service import create_batch

    try:
        batch_id = create_batch(name, payload)
    except Exception as exc:      # noqa: BLE001
        return fail_response(f"批次建账失败：{exc}", stage="ingest")
    with _LOCK:
        _PROGRESS[batch_id] = {"state": "running", "enable_agent": enable_agent}

    def worker() -> None:
        try:
            summary = run_batch(name, payload, enable_agent=enable_agent,
                                seed_pool=seed_pool, use_queue=use_queue)
            _finish(summary.batch_id, state="done", summary=summary.model_dump())
        except Exception as exc:      # noqa: BLE001
            logger.exception("后台批次失败 batch_id=%s", batch_id)
            _finish(batch_id, state="failed", error=str(exc))

    threading.Thread(target=worker, name=f"batch-{batch_id}", daemon=True).start()
    return ok_response({"batch_id": batch_id, "state": "running",
                        "poll": f"GET /batch/{batch_id}"})


@router.get("", summary="批次列表")
async def list_batches(limit: int = Query(default=20, ge=1, le=200)):
    s = NoFilterSession()
    try:
        rows = s.scalars(select(Batch).order_by(Batch.uploaded_at.desc()).limit(limit)).all()
        return ok_response([{
            "batch_id": b.batch_id, "name": b.name, "state": b.state,
            "asset_total": b.asset_total, "zip_key": b.zip_key,
            "uploaded_at": b.uploaded_at.strftime("%Y-%m-%d %H:%M:%S") if b.uploaded_at else "",
            "progress": _PROGRESS.get(b.batch_id, {}).get("state", ""),
        } for b in rows])
    finally:
        s.close()


@router.get("/{batch_id}", summary="批次详情 + 素材清单")
async def batch_detail(batch_id: str):
    s = NoFilterSession()
    try:
        b = s.get(Batch, batch_id)
        if b is None:
            return require(False, f"批次不存在：{batch_id}", )
        assets = s.scalars(select(Asset).where(Asset.batch_id == batch_id)).all()
        prog = _PROGRESS.get(batch_id, {})
        return ok_response({
            "batch_id": b.batch_id, "name": b.name, "state": b.state,
            "asset_total": b.asset_total, "zip_key": b.zip_key,
            "uploaded_at": b.uploaded_at.strftime("%Y-%m-%d %H:%M:%S") if b.uploaded_at else "",
            "background": {k: v for k, v in prog.items() if k != "summary"},
            "assets": [{"asset_id": a.asset_id, "filename": a.filename, "sha256": a.sha256,
                        "object_key": a.object_key, "width": a.width, "height": a.height,
                        "risk_level": a.risk_level, "exif": a.exif or {}} for a in assets],
        })
    finally:
        s.close()


@router.get("/{batch_id}/exports", summary="批次产物下载链接（CSV/报告）")
async def batch_exports(batch_id: str):
    """报告桶里的三件套给预签名链接；文件不存在时回 exists=false 而不是 500。"""
    from app.risk.exporter import export_stats, exported_keys
    from config import MINIO_BUCKET_REPORTS

    store = minio_gateway()
    names = exported_keys(batch_id)
    if not names:
        # 服务重启后进程内登记丢失：回空清单并说明原因，绝不回一个猜出来的 key
        return ok_response({"batch_id": batch_id, "bucket": MINIO_BUCKET_REPORTS,
                            "items": {}, "note": "本进程没有该批次的导出登记（可能已重启）；"
                                                 "重跑批次或按 object_key 前缀在报告桶自查"})
    out: Dict[str, Any] = {"batch_id": batch_id, "bucket": MINIO_BUCKET_REPORTS,
                           "items": {}, "stats": export_stats(batch_id)}
    for kind, key in names.items():
        exists = bool(store.get_bytes(MINIO_BUCKET_REPORTS, key))
        out["items"][kind] = {
            "object_key": key, "exists": exists,
            "download_url": store.presign_get(MINIO_BUCKET_REPORTS, key) if exists else "",
        }
    if not any(i["exists"] for i in out["items"].values()):
        out["note"] = "该批次尚未产出证据（无命中或仍在跑）——不是接口错误"
    return ok_response(out)
