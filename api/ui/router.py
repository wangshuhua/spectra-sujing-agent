# -*- coding: utf-8 -*-
"""api.ui.router —— 演示 UI 的只读数据出口（BFF）。

为什么要有这一层
----------------
前端要的是"系统真的跑起来了"的画面：一批素材 → 看到框出来并抠掉的元素 →
元素进了图谱 → 检索出命中来源与相似度。这些数据的**权威来源分散在 7 个接口**
（batch / element / graph / retrieval / risk / agent / health），让浏览器串 7 次
请求会把编排逻辑（谁依赖谁、哪些字段该脱敏）写进前端 —— 那部分逻辑一旦和
后端不一致，画面就是假的。所以后端出一个聚合口。

★ 图像出口 /ui/image：mock 模式下 presign_get() 返回的是**服务器本地路径**，
  浏览器拿不到。演示必须展示真实品牌像素（不是占位数字），所以统一由服务端
  把字节读出来回给前端。图片字节只走这一条路：
  **不进对话消息**（网关有 nginx 体积上限，曾因此 413 打断整条会话）、
  **不进图数据库**（R4：图像字节永不进图）。
★ 本层只读：不写库、不改状态；写操作仍走各自的业务接口。
★ Evidence 表**没有 batch_id / matched_element_id**：证据是按 element_id 存的，
  批次视图必须先拿到本批次的 element 集合再逐个取证据（下面按这个口径写）。
"""
import logging
from typing import Any, Dict, List
from urllib.parse import quote

from fastapi import APIRouter, Query, Response
from fastapi.responses import FileResponse
from sqlalchemy import func, select

from api.envelope import fail_response, ok_response, require
from config import (GRAPH_BACKEND, MINIO_BUCKET_CROPS, MINIO_BUCKET_ELEMENTS,
                    MINIO_BUCKET_ORIGINALS, VECTOR_BACKEND, mock_mode, resolve_engine)
from core.storage import minio_gateway
from database import NoFilterSession
from model import Asset, Batch, Element
from model import Evidence as EvidenceORM
from utils import static_index_response

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/ui", tags=["演示 UI"])

_EXT_CT = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
           ".webp": "image/webp", ".gif": "image/gif"}
# 证据一次最多取多少条：批次视图给人看，不是导出口（导出走 /risk/export）
_MAX_EVIDENCE_ROWS = 300


def _content_type(key: str) -> str:
    lower = (key or "").lower()
    for ext, ct in _EXT_CT.items():
        if lower.endswith(ext):
            return ct
    return "application/octet-stream"


@router.get("/", summary="演示 UI 首页")
async def index():
    return static_index_response()


@router.get("/image", summary="取图像字节（原图 / 元素 RGBA / mask）")
async def image(
    element_id: str = Query(default=""),
    asset_id: str = Query(default=""),
    which: str = Query(default="rgba", pattern="^(original|rgba|mask)$"),
):
    """把 MinIO/mock 里的字节回给浏览器。element_id 优先于 asset_id。"""
    store = minio_gateway()
    bucket = key = ""
    s = NoFilterSession()
    try:
        if element_id:
            e = s.scalars(select(Element).where(Element.element_id == element_id)).first()
            if e is None:
                return require(False, f"元素不存在：{element_id}")
            if which == "original":
                a = s.get(Asset, e.asset_id)
                bucket, key = MINIO_BUCKET_ORIGINALS, (a.object_key if a else "")
            else:
                bucket = MINIO_BUCKET_ELEMENTS
                key = e.rgba_key if which == "rgba" else e.mask_key
        elif asset_id:
            a = s.get(Asset, asset_id)
            if a is None:
                return require(False, f"素材不存在：{asset_id}")
            bucket, key = MINIO_BUCKET_ORIGINALS, a.object_key
        else:
            return require(False, "element_id 与 asset_id 至少给一个")
    finally:
        s.close()
    if not key:
        return require(False, f"没有 {which} 产物（object_key 为空）")

    # mock 模式直接 sendfile：省一次整图读进内存，也便于浏览器流式解码
    path = store.local_path(bucket, key) if store._client is None else None
    if path:
        return FileResponse(path, media_type=_content_type(key))
    payload = store.get_bytes(bucket, key)
    if payload is None:
        return require(False, f"像素账里没有这个对象：{bucket}/{key}")
    return Response(content=payload, media_type=_content_type(key),
                    headers={"Cache-Control": "private, max-age=300"})


def _candidate_thumb_url(row) -> str:
    """候选图的取图 URL：优先真 MinIO key，其次 element:// 引用交给 /ui/thumb 解析。"""
    from model import Evidence as _EV   # noqa: F401  (类型已定，这里只为可读性)

    key = str((row.trace or {}).get("candidate_thumbnail_key") or "")
    if not key:
        return ""
    # ★ 必须 quote：底库参照的 key 里带 `#`（ref_brands/nike#e1/rgba.png）。
    #   不转义时 `#` 后面的整段被当成 URL fragment 丢掉，服务端只收到
    #   `ref_brands/nike` → 读不到对象 → 界面回一段 JSON 错误、那一格没有图。
    #   现象极易被误判成"对象存储不稳定"，实际是 URL 语法。safe="" 连 `/` 一起编。
    return "/ui/thumb?key=" + quote(key, safe="")


def _best_source_pics(rows: List[Dict[str, Any]], element_id: str) -> Dict[str, Dict[str, Any]]:
    """source_key → 该来源的代表图（同一来源被多条证据命中时取分数最高的那张）。

    入参用**证据列表已经算好的 dict 行**，不重新查库：保证图谱中环显示的品牌图
    与下面证据列表里显示的是同一张，不会出现"列表有图、图谱没图"的割裂。
    """
    from app.graph.writer import _source_key

    best: Dict[str, Dict[str, Any]] = {}
    brand_best: Dict[str, Dict[str, Any]] = {}
    for r in rows:
        if r.get("element_id") != element_id:
            continue
        url = r.get("candidate_thumb_url") or ""
        if not url:
            continue
        brand = str(r.get("candidate_brand") or "")
        pic = {"url": url, "brand": brand, "domain": r.get("domain") or "",
               "score": float(r.get("final_score") or 0)}
        skey = _source_key(r.get("source_url") or "", r.get("domain") or "")
        if pic["score"] >= float(best.get(skey, {}).get("score", -1.0)):
            best[skey] = pic
        # ★ 同一个品牌的图还要挂到**品牌节点**上。
        #   图库里有 `<brand>#trademark` 这类节点（app.graph.writer 建的），
        #   但它的 source_url 是 `seed://<element_uuid>`，_source_key 推不出品牌名
        #   → 只按 source_key 匹配的话品牌节点永远没图，中环最该露脸的那几个
        #   圆点反而全是空的。
        if brand:
            bkey = f"{brand.lower()}#trademark"
            if pic["score"] >= float(brand_best.get(bkey, {}).get("score", -1.0)):
                brand_best[bkey] = pic
    best.update({k: v for k, v in brand_best.items() if k not in best})
    return best


def _attach_source_pics(nodes: List[Dict[str, Any]],
                        best_pic: Dict[str, Dict[str, Any]]) -> None:
    """把代表图挂到对应 Source 节点上（就地改）。"""
    for n in nodes:
        if n.get("label") != "Source":
            continue
        pic = best_pic.get(n.get("id")) or {}
        if pic.get("url"):
            n["image_url"] = pic["url"]
        # 标题优先显示品牌：中环一眼能认出"比中了谁家的图"
        if pic.get("brand"):
            n["title"] = f"{pic['brand']}·{pic.get('domain') or n.get('domain') or ''}".rstrip("·")


@router.get("/evidence/{evidence_id}", summary="单条证据（含候选图与回放）")
async def evidence_view(evidence_id: str):
    s = NoFilterSession()
    try:
        r = s.get(EvidenceORM, evidence_id)
        if r is None:
            return require(False, f"证据不存在：{evidence_id}")
        return ok_response({
            "evidence_id": r.evidence_id, "element_id": r.element_id,
            "source_url": r.source_url, "domain": r.domain, "domain_type": r.domain_type,
            "sim_global": r.sim_global, "geo_inlier_ratio": r.geo_inlier_ratio,
            "feat_matches": r.feat_matches, "final_score": r.final_score,
            "risk_level": r.risk_level, "rationale": r.rationale,
            "candidate_brand": getattr(r, "candidate_brand", "") or "",
            "trace": r.trace or {},
            "is_reference": bool((r.trace or {}).get("is_reference")),
            "thumb_url": f"/ui/image?element_id={r.element_id}&which=rgba",
            "candidate_thumb_url": _candidate_thumb_url(r),
        })
    finally:
        s.close()


def _evidence_rows(element_ids: List[str], limit: int = _MAX_EVIDENCE_ROWS) -> List[Dict[str, Any]]:
    """按 element_id 集合取证据（DB 权威；不猜列名）。

    ★ 排序必须在 SQL 里做，不能"先 limit 再在内存排"：
      一个批次 674 条证据、界面只截 300 条。原先按 `created_at desc` 取前 300
      再交给前端，等于**随机丢掉分数最高的那批** —— 底库参照命中（真正要给人
      看的举证）整批消失，界面上 8 个元素的 Top1 全是 `seed://<uuid>`。
      观感上就是"检索没查出有意义的东西"，实际是取数口径把证据洗掉了。
    ★ SQLite 没有 NULLS LAST：`is_reference` 存在 trace(JSON) 里，
      所以先在 SQL 里按 final_score 降序取够本，再在内存里把底库参照提到前面
      （身份排序只影响展示顺序，不影响哪些证据被选中）。
    """
    if not element_ids:
        return []
    s = NoFilterSession()
    try:
        rows = s.scalars(select(EvidenceORM)
                         .where(EvidenceORM.element_id.in_(element_ids))
                         .order_by(EvidenceORM.final_score.desc())
                         .limit(limit)).all()
    finally:
        s.close()
    out = [{
        "evidence_id": r.evidence_id, "element_id": r.element_id,
        "source_url": r.source_url, "domain": r.domain, "domain_type": r.domain_type,
        "sim_global": r.sim_global, "geo_inlier_ratio": r.geo_inlier_ratio,
        "feat_matches": r.feat_matches, "watermark_hit": r.watermark_hit,
        "exif_hit": r.exif_hit, "final_score": r.final_score, "risk_level": r.risk_level,
        "rationale": r.rationale,
        # 候选身份：命中的是**哪个品牌的哪张参照图**，以及那张图的取图地址。
        # 只给 element_id 的话界面就是一串 uuid，看不出"跑出了功能"。
        "candidate_brand": getattr(r, "candidate_brand", "") or "",
        "trace": r.trace or {},
        # 命中候选的**身份**：底库品牌参照 vs 库内/外部图库素材。
        # 分栏展示（界面上"底库命中"和"图库命中"两列），因为两类候选的
        # 法律含义不同：前者是权利方自己的参照图，后者是被查到的使用方素材。
        "is_reference": bool((r.trace or {}).get("is_reference")),
        "created_at": r.created_at.strftime("%Y-%m-%d %H:%M:%S") if r.created_at else "",
        # query 侧（本图元素）与 candidate 侧（命中的那张图）分开给：
        # 界面上左右并排看"我的元素 vs 命中的图"，这才叫筛查结果。
        "thumb_url": f"/ui/image?element_id={r.element_id}&which=rgba",
        "candidate_thumb_url": _candidate_thumb_url(r),
    } for r in rows]
    # 底库参照优先（同批内稳定：身份 → 分数 → 时间）
    out.sort(key=lambda d: (not d["is_reference"], -float(d.get("final_score") or 0.0),
                            d["created_at"]))
    return out


@router.get("/thumb", summary="按 object key 取缩略图（命中候选的图）")
async def thumb(key: str = Query(..., description="Evidence.candidate_thumbnail_key")):
    """证据表里的候选缩略图引用可能是两种形态，都要能出图：

    - `seed://<element_id>/thumb.png`：种子池引用（当前检索链路的产物形态）。
      它**不是** MinIO key，直接拿去读必然 404 —— 解析出 element_id 走元素图层。
    - 真实 MinIO key：按 sj-elements → sj-originals 顺序找。
    """
    # 两种引用形态都解析成 element_id：
    #   seed://<eid>/thumb.png —— 历史形态（底库/种子池）
    #   element://<eid>        —— 当前形态（候选就是这个元素自己）
    for prefix in ("seed://", "element://"):
        if key.startswith(prefix):
            eid = key[len(prefix):].split("/")[0]
            if eid:
                return await image(element_id=eid, asset_id="", which="rgba")
            return require(False, f"缩略图引用解析不出 element_id：{key}")
    store = minio_gateway()
    for bucket in (MINIO_BUCKET_ELEMENTS, MINIO_BUCKET_ORIGINALS, MINIO_BUCKET_CROPS):
        path = store.local_path(bucket, key) if store._client is None else None
        if path:
            return FileResponse(path, media_type=_content_type(key))
        payload = store.get_bytes(bucket, key)
        if payload is not None:
            return Response(content=payload, media_type=_content_type(key),
                            headers={"Cache-Control": "private, max-age=300"})
    return require(False, f"像素账里没有这个缩略图：{key}")


@router.get("/overview", summary="系统水位（诚实面板：现在哪些是真的）")
async def overview():
    mm = mock_mode()
    fake = [k for k, v in mm.items() if not v]
    # 多模态能力位逐个上报（detector/segmenter/embed/matcher）——
    # 检测这一路尤其关键：stub 检测器不看像素，框落在白底上，
    # 后面的向量与检索会"全流程无错但结果全废"。
    from config import is_real_capability

    model_caps = {k: bool(is_real_capability(k))
                  for k in ("detector", "segmenter", "ocr", "body",
                            "embed_dino", "embed_clip", "embed_text", "matcher")}
    fake_models = [k for k, v in model_caps.items() if not v]
    s = NoFilterSession()
    try:
        n_batch = s.scalar(select(func.count()).select_from(Batch)) or 0
        n_asset = s.scalar(select(func.count()).select_from(Asset)) or 0
        n_element = s.scalar(select(func.count()).select_from(Element)) or 0
        n_evidence = s.scalar(select(func.count()).select_from(EvidenceORM)) or 0
        batches = s.scalars(select(Batch).order_by(Batch.uploaded_at.desc()).limit(10)).all()
        recent = [{"batch_id": b.batch_id, "name": b.name, "state": b.state,
                   "asset_total": b.asset_total,
                   "uploaded_at": b.uploaded_at.strftime("%Y-%m-%d %H:%M:%S") if b.uploaded_at else ""}
                  for b in batches]
    finally:
        s.close()
    return ok_response({
        "counts": {"batch": n_batch, "asset": n_asset,
                   "element": n_element, "evidence": n_evidence},
        "recent_batches": recent,
        "agent_engine": resolve_engine(),
        "vector_backend": VECTOR_BACKEND,
        "graph_backend": GRAPH_BACKEND,
        "deps": mm,
        "model_capabilities": model_caps,
        "not_real": fake,
        "not_real_models": fake_models,
        "note": ("以下能力位当前未接真实后端：" + ", ".join(fake)) if fake else "全部为真实后端",
    })


@router.get("/batch/{batch_id}", summary="一个批次的完整画面（素材→元素→证据→图谱引用）")
async def batch_view(batch_id: str):
    from api.decompose.router import _element_rows

    s = NoFilterSession()
    try:
        b = s.get(Batch, batch_id)
        if b is None:
            return require(False, f"批次不存在：{batch_id}")
        assets = s.scalars(select(Asset).where(Asset.batch_id == batch_id)).all()
        assets_out = [{
            "asset_id": a.asset_id, "filename": a.filename, "risk_level": a.risk_level,
            "width": a.width, "height": a.height, "sha256": a.sha256,
            "image_url": f"/ui/image?asset_id={a.asset_id}&which=original",
        } for a in assets]
    finally:
        s.close()

    elements_out: List[Dict[str, Any]] = []
    for a in assets_out:
        for r in _element_rows(asset_id=a["asset_id"]):
            d = r.model_dump()
            # bbox 是 {x,y,w,h}（像素）：前端直接按原图尺寸叠框，不再二次换算
            d["rgba_url"] = f"/ui/image?element_id={d['element_id']}&which=rgba"
            d["mask_url"] = f"/ui/image?element_id={d['element_id']}&which=mask"
            d["original_url"] = f"/ui/image?element_id={d['element_id']}&which=original"
            elements_out.append(d)

    evidences = _evidence_rows([e["element_id"] for e in elements_out])
    hit_elements = sorted({e["element_id"] for e in evidences})
    degraded = [e for e in elements_out if (e.get("extra") or {}).get("pixels_degraded")]
    embedded = [e for e in elements_out if not (e.get("extra") or {}).get("pixels_degraded")]
    return ok_response({
        "batch_id": b.batch_id, "name": b.name, "state": b.state,
        "assets": assets_out,
        "elements": elements_out,
        "evidences": evidences,
        "summary": {
            "asset_total": len(assets_out), "element_total": len(elements_out),
            "evidence_total": len(evidences), "elements_with_hit": len(hit_elements),
            # 诚实面板：分解出多少 / 真的进了向量库多少 / 因为没像素被跳过多少
            "embedded_total": len(embedded), "skipped_no_pixels": len(degraded),
            # ★ 可直接检索的第一个元素：给**调用方**（智能体/脚本）当默认靶子。
            #   不指定这个字段时，调用方普遍取 elements[0] —— 而 elements 按
            #   "水印文字优先 + conf 降序"排，水印恰恰最容易是无像素的 OCR 路，
            #   于是"点第一个必报错"（实测 b_e93cc61f：智能体取 #0 检索直接失败）。
            "searchable_element_id": (embedded[0]["element_id"] if embedded else ""),
            "degraded_elements": [{"element_id": d["element_id"],
                                   "category": d.get("category"),
                                   "source_path": d.get("source_path"),
                                   "note": (d.get("extra") or {}).get("pixels_note", "")}
                                  for d in degraded],
        },
        "graph": {"element_nodes": len(elements_out), "backend": GRAPH_BACKEND,
                  "subgraph_url": "/graph/subgraph?element_id=<id>",
                  "note": "图谱节点只带 object_key/vector_ref，图像字节不进图（R4）"},
    })


def _rebuild_subgraph(element_id: str) -> Dict[str, Any]:
    """图库里没有该节点时，从事实账（element + evidence 表）重建邻域视图。

    为什么需要：图谱回写写进的是 graph_gateway —— 图库不可达时它是**进程内存图**，
    服务一重启就空。而事实账（PG/SQLite）才是权威源，元素与证据一直在。
    这里按 `app.graph.writer` 完全相同的建边口径（FROM_SOURCE / RESTRICTED_BY）
    重算一遍邻域，只用于**展示**，不写回图库 —— 视图不是第二份事实。
    """
    from core.storage import graph_gateway

    s = NoFilterSession()
    try:
        e = s.scalars(select(Element).where(Element.element_id == element_id)).first()
        if e is None:
            return {}
        # ★ 按 final_score 降序取，不能按 created_at：
        #   这是 _evidence_rows 里修过的同一个坑在第二个地方复发 —— 那里写的是
        #   "先 limit 再在内存排 = 随机丢掉分数最高的那批"。按时间取 30 条时，
        #   界面中环挤满的全是 seed://<element_uuid> 这种近重复候选（28/28），
        #   真品牌命中（gettyimages / visualchina / shutterstock）整批不在视图里，
        #   图谱看起来就是"一堆 uuid 圆点"。
        #   底库参照的身份不在 source_url 里（它是 seed://），而在
        #   evidence.trace.candidate_brand / candidate_thumbnail_key 里，
        #   所以取够本之后由 _best_source_pics 按身份补图与标题。
        evs = s.scalars(select(EvidenceORM).where(EvidenceORM.element_id == element_id)
                        .order_by(EvidenceORM.final_score.desc()).limit(30)).all()
        nodes: List[Dict[str, Any]] = [{
            "id": e.element_id, "label": "Element", "category": e.category,
            "brand": e.brand, "risk_level": "",
            "object_key": e.rgba_key, "image_url": f"/ui/image?element_id={e.element_id}&which=rgba",
        }]
        edges: List[Dict[str, Any]] = []
        seen_src = set()
        for ev in evs:
            from app.graph.writer import _license_key, _source_key
            skey = _source_key(ev.source_url, ev.domain)
            if skey not in seen_src:
                seen_src.add(skey)
                nodes.append({"id": skey, "label": "Source", "domain": ev.domain,
                              "domain_type": ev.domain_type,
                              "title": ev.domain or skey.split("#")[0]})
                lkey = _license_key(ev)
                nodes.append({"id": lkey, "label": "License", "license_type": lkey,
                              "title": lkey})
                edges.append({"src": skey, "dst": lkey, "type": "RESTRICTED_BY"})
            # FROM_SOURCE 是元素→来源的边，一条证据一条（分数挂在边上）
            edges.append({"src": e.element_id, "dst": skey, "type": "FROM_SOURCE",
                          "score": ev.final_score})
    finally:
        s.close()
    st = graph_gateway().status()
    return {"root": element_id, "depth": 1, "backend": st.get("backend"),
            "persistent": st.get("persistent"), "nodes": nodes, "edges": edges,
            "note": "视图由事实账重建（图库为进程内存图或未回写）；建边口径同 app.graph.writer"}


@router.get("/element/{element_id}", summary="单元素详情 + 邻域子图 + 证据")
async def element_view(element_id: str):
    from api.decompose.router import _element_rows
    from api.graph.router import subgraph as _subgraph

    rows = _element_rows(element_id=element_id)
    if not rows:
        return require(False, f"元素不存在：{element_id}")
    d = rows[0].model_dump()
    d["rgba_url"] = f"/ui/image?element_id={element_id}&which=rgba"
    d["mask_url"] = f"/ui/image?element_id={element_id}&which=mask"
    d["original_url"] = f"/ui/image?element_id={element_id}&which=original"

    sg = await _subgraph(element_id=element_id, depth=1)
    # 子图取不到（图谱回写未跑/内存图已随重启清空）不算这个接口的失败：
    # 退到事实账重建视图，并在 note 里说清这个视图是"重算"的，不是从图库读出来的
    sg_ok = bool(isinstance(sg, dict) and sg.get("isSuccess"))
    view = (sg.get("data") or {}) if sg_ok else _rebuild_subgraph(element_id)
    note = "" if sg_ok else "图库邻域不可用：" + str((sg or {}).get("errorMessage", "")).strip()
    if not sg_ok and not view.get("nodes"):
        note += "；事实账里也没有该元素的证据可重建"
    evidences = _evidence_rows([element_id], limit=50)
    # 从图库真读出的那条路径（backend=openspg/neo4j）走不到 _rebuild_subgraph，
    # 而图库节点本来就不带像素（R4：图像字节不进图）—— 若不在这里补图，
    # 中环就只剩空心圆 + 域名文字，"图谱化展示"在观感上等于没做。
    # 两条路径统一在这里补：_rebuild_subgraph 已挂过图的，这里按同口径覆盖也无害。
    _attach_source_pics(view.get("nodes") or [], _best_source_pics(evidences, element_id))
    return ok_response({
        "element": d,
        "subgraph": view,
        "subgraph_note": note,
        "evidences": evidences,
    })
