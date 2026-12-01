# -*- coding: utf-8 -*-
"""api.decompose.router —— L2 元素：查询 / 取图 / 人工框选修正后单元素重算。

接口
----
  D.1 GET  /decompose/elements            ?asset_id= 或 ?batch_id=（二选一）
  D.2 GET  /decompose/elements/{id}       单元素全字段（含 vector_ref / 指纹）
  D.3 GET  /decompose/elements/{id}/image ?which=original|rgba|mask
                                          → 预签名 URL（mock 模式回本地路径）
  D.4 POST /decompose/elements/{id}/refix 人工改框/改类别 → 只重算该元素

为什么要 D.3
-----------
复核工作台要"看得见框在哪、裁出来是什么样"，否则人无法判断该不该改。
元素图**只在 MinIO**，DB 只有 object_key —— 这条链路正是 §5.1 的账物一致约束。

为什么 refix 只重算单元素
------------------------
整图重跑会重算同图其它元素并覆盖它们的人工修正结果（实测踩过：第二次改框把
第一次的修正冲掉）。这里 embed → retrieve → persist 只围绕该 element_id，
原图与原元素行都不动，改错的元素可由 review 表追溯。
"""
import logging
from typing import Optional

from fastapi import APIRouter, Query
from sqlalchemy import select

from api.decompose.schemas import RefixRequest
from api.envelope import fail_response, ok_response, require
from config import MINIO_BUCKET_ELEMENTS, MINIO_BUCKET_ORIGINALS
from contexts import ctx_update_by
from core.contracts import ElementLayer
from core.storage import minio_gateway
from database import NoFilterSession
from model import Asset, Element
from app.pipeline import refix_element

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/decompose", tags=["L2 分解与人工修正"])


def _element_rows(asset_id: str = "", batch_id: str = "", element_id: str = ""):
    s = NoFilterSession()
    try:
        stmt = select(Element)
        if element_id:
            stmt = select(Element).where(Element.element_id == element_id)
        elif asset_id:
            stmt = select(Element).where(Element.asset_id == asset_id)
        elif batch_id:
            stmt = select(Element).where(Element.batch_id == batch_id)
        return [_to_layer(e) for e in s.scalars(stmt).all()]
    finally:
        s.close()


def _to_layer(e: Element) -> ElementLayer:
    return ElementLayer(
        element_id=e.element_id, asset_id=e.asset_id, batch_id=e.batch_id,
        category=e.category, bbox=e.bbox or {}, source_path=e.source_path, conf=e.conf,
        crop_ratio=e.crop_ratio, mask_key=e.mask_key, rgba_key=e.rgba_key,
        brand=e.brand, source_domain=e.source_domain, dino_fingerprint=e.dino_fingerprint,
        clip_fingerprint=e.clip_fingerprint, is_copyright_stock=e.is_copyright_stock,
        license_status=e.license_status, is_manual_fixed=e.is_manual_fixed, reviewer=e.reviewer,
        # 诚实标记：给 UI / agent 用。pixels_degraded=True 的元素**不在向量库里**，
        # 对它做"没查到"的解读是错的 —— 它根本没被比对过。
        extra={"pixels_degraded": bool(getattr(e, "pixels_degraded", False)),
               "pixels_note": getattr(e, "pixels_note", "") or ""},
    )


@router.get("/elements", summary="元素列表（按 asset 或 batch）")
async def list_elements(asset_id: str = Query(default=""), batch_id: str = Query(default="")):
    if not asset_id and not batch_id:
        return require(False, "asset_id 与 batch_id 至少给一个")
    items = _element_rows(asset_id=asset_id, batch_id=batch_id)
    return ok_response({"asset_id": asset_id, "batch_id": batch_id,
                        "total": len(items), "items": [i.model_dump() for i in items]})


@router.get("/elements/{element_id}", summary="单元素详情")
async def get_element(element_id: str):
    items = _element_rows(element_id=element_id)
    if not items:
        return require(False, f"元素不存在：{element_id}")
    return ok_response(items[0].model_dump())


@router.get("/elements/{element_id}/image", summary="元素取图（原图/RGBA/mask）")
async def element_image(element_id: str, which: str = Query(default="rgba",
                                                            pattern="^(original|rgba|mask)$")):
    items = _element_rows(element_id=element_id)
    if not items:
        return require(False, f"元素不存在：{element_id}")
    layer = items[0]
    store = minio_gateway()
    if which == "original":
        s = NoFilterSession()
        try:
            a = s.get(Asset, layer.asset_id)
            key = a.object_key if a else ""
        finally:
            s.close()
        bucket = MINIO_BUCKET_ORIGINALS
    else:
        key = layer.rgba_key if which == "rgba" else layer.mask_key
        bucket = MINIO_BUCKET_ELEMENTS
    if not key:
        return require(False, f"该元素没有 {which} 产物（object_key 为空）")
    exists = bool(store.get_bytes(bucket, key))
    return ok_response({
        "element_id": element_id, "which": which, "bucket": bucket, "object_key": key,
        "exists": exists, "url": store.presign_get(bucket, key) if exists else "",
    })


@router.post("/elements/{element_id}/refix", summary="人工修正框/类别并只重算该元素")
async def refix(element_id: str, req: RefixRequest):
    if req.category not in ElementLayer.categories():
        return require(False, f"category 必须在闭集内：{ElementLayer.categories()}")
    if req.reviewer:
        # refix_element 在**同一调用栈**里读 ctx_update_by 落到 element.reviewer，
        # 所以这里 set 有效；但换成异步后台任务时 contextvar 不会跨线程传播，
        # 届时必须把 reviewer 作为显式参数传下去（别依赖上下文兜底）。
        ctx_update_by.set(req.reviewer)
    try:
        out = refix_element(element_id, req.bbox.model_dump(), req.category)
    except ValueError as exc:      # 元素不存在等业务性错误 → 明确回失败
        return fail_response(str(exc), stage="decompose")
    except Exception as exc:      # noqa: BLE001
        logger.exception("人工修正重算失败 element_id=%s", element_id)
        return fail_response(f"重算失败：{exc}", stage="decompose")
    return ok_response(out)
