"""特征抽取 → Milvus upsert（§8 第 3 步 / §5.2）。

三个表征同时写入（谁负责召回、谁负责精度，见 §3.2）：
  sj_dino_element  DINOv2 1024d  召回主力（抗裁剪/调色/遮挡）
  sj_clip_element  Chinese-CLIP 1024d  召回补集（文搜图、仿冒字标、矢量重绘）
  sj_logo_reg      商标自注册库（种子池主线 —— R1：外部反查接口不可用）

幂等键 = `sha256 + model_ver`（§5.5）：同一元素重复入库只覆盖不增行，
失败只重跑该元素，这是"改判即时回流"的前提。
★ 换 embedding 模型必须全量重刷向量库 → 写 model_ver 表才能做 A/B 与灰度回滚。
"""
from __future__ import annotations

import logging
import time
from typing import Dict, List

from sqlalchemy import select

from config import (
    COLL_CLIP,
    COLL_DINO,
    COLL_LOGO,
    MODEL_REGISTRY,
    VECTOR_DIM,
)
from core.contracts import ElementLayer
from core.models.registry import get_embedder_clip, get_embedder_dino, registry_snapshot
from core.storage import keyword_store, minio_gateway, vector_gateway
from config import MINIO_BUCKET_ELEMENTS
from core.models.base import fingerprint
from config import is_real_capability
from database import NoFilterSession
from model import Element, ModelVer
from utils import dedupe_keep_order

logger = logging.getLogger(__name__)


def ensure_model_registry() -> None:
    """把 config.MODEL_REGISTRY 落进 model_ver（幂等）。"""
    s = NoFilterSession()
    try:
        for row in registry_snapshot():
            exists = s.get(ModelVer, row["registry_key"])
            if exists is None:
                s.add(ModelVer(**row))
            else:
                exists.model_id = row["model_id"]
                exists.dim = row["dim"]
                exists.metric = row["metric"]
                exists.version = row["version"]
                exists.is_stub = row["is_stub"]
                exists.is_active = True
        s.commit()
        logger.info("model_ver 注册表已刷新：%d 项（dim 锁 %d）", len(registry_snapshot()), VECTOR_DIM)
    finally:
        s.close()


def active_version(registry_key: str) -> str:
    s = NoFilterSession()
    try:
        row = s.get(ModelVer, registry_key)
        return row.version if row else MODEL_REGISTRY.get(registry_key, {}).get("version", "unknown")
    finally:
        s.close()


def embed_elements(layers: List[ElementLayer]) -> Dict[str, int]:
    """双塔入库 + 词账登记。返回各 collection 写入计数。"""
    dino, clip = get_embedder_dino(), get_embedder_clip()
    vec = vector_gateway()
    store = minio_gateway()
    kw = keyword_store()
    counts = {COLL_DINO: 0, COLL_CLIP: 0, COLL_LOGO: 0}
    dino_ver, clip_ver = active_version("embed_dino"), active_version("embed_clip")

    for layer in layers:
        # 幂等指纹：像素产物 key（内容寻址）+ 模型版本 —— 换模型必然产生新指纹 → 触发重刷
        fp_dino = fingerprint(layer.rgba_key or layer.element_id, dino_ver)
        fp_clip = fingerprint(layer.rgba_key or layer.element_id, layer.description, clip_ver)

        # 真模型模式下**绝不把伪指纹留在内存 layer 上**（只落 DB 当幂等/重刷键）。
        # 反例（真踩过）：这里顺手赋了值，同一次运行内刚入库的元素就带着伪指纹，
        # 检索侧 _query_vector 于是拿 pseudo_vector(伪指纹) 去查库里刚写进去的**真向量**，
        # 相似度恒 ~0 → 自查不中、全员乱序，现象和"模型召回差"一模一样，极难归因。
        # 实测：入库后 peek 到的向量与直接 embed 的向量 cos=1.0，但查询向量 cos=0.019。
        if not (is_real_capability("embed_dino") and is_real_capability("embed_clip")):
            layer.dino_fingerprint, layer.clip_fingerprint = fp_dino, fp_clip

        src = store.local_path(MINIO_BUCKET_ELEMENTS, layer.rgba_key) or (layer.rgba_key or layer.element_id)
        bbox_t = (layer.bbox.x, layer.bbox.y, layer.bbox.w, layer.bbox.h)

        scalars = {
            "category": layer.category,
            "brand": layer.brand,
            "batch_id": layer.batch_id,
            "source_domain": layer.source_domain,
            "is_copyright_stock": layer.is_copyright_stock,
            "crop_ratio": layer.crop_ratio,
            "license_status": layer.license_status,
            "created_ts": int(time.time()),
        }
        try:
            vec.upsert(COLL_DINO, layer.element_id, dino.embed_image(src, bbox_t), scalars)
            counts[COLL_DINO] += 1
            clip_scalars = dict(scalars, text_queryable=bool(layer.description or layer.ocr_text))
            vec.upsert(COLL_CLIP, layer.element_id,
                       clip.embed_image(src, bbox_t, caption=layer.description or layer.ocr_text), clip_scalars)
            counts[COLL_CLIP] += 1
        except Exception as exc:
            logger.error("元素 %s 向量入库失败（只重跑该元素，§5.5）：%s", layer.element_id, exc)
            continue

        # 商标元素进 logo 自注册库（种子池主线）
        if layer.category == "标识" and layer.brand:
            vec.upsert(COLL_LOGO, f"{layer.brand}#{layer.element_id}",
                       clip.embed_image(src, bbox_t, caption=layer.brand),
                       {"brand": layer.brand, "reg_no": "", "class": layer.category, "region": "CN"})
            counts[COLL_LOGO] += 1

        # 词账登记：水印编号 / EXIF stock-id / 图库 ID（向量必翻车的场景由此兜底）
        # ★ 这里刻意**不叫 text**：上面 `text = embed_text(...)` 是本函数的主变量，
        #   循环变量同名会把整个函数作用域里的 text 变成局部名，
        #   导致向量入库那条表达式 UnboundLocalError（真踩过，报错信息还很不显眼）。
        for doc_id, body_text in [t for t in dedupe_keep_order([
            (f"wm:{layer.element_id}", layer.watermark_no),
            (f"brand:{layer.element_id}", layer.brand),
            (f"domain:{layer.element_id}", layer.source_domain),
        ]) if t[1]]:
            kw.index(doc_id, body_text, {"element_id": layer.element_id, "batch_id": layer.batch_id})

        _update_fingerprints(layer.element_id, fp_dino, fp_clip)

    vec.save_mock()
    logger.info("特征入库：%s（dim=%d metric=COSINE，幂等键 sha256+model_ver）", counts, VECTOR_DIM)
    return counts


def index_seed_pool(seeds: List[dict]) -> int:
    """种子池入库（P1 阶段主线，先解决数据门禁 R1）。

    seed = {"logo_id","brand","image_path","description","reg_no","class","region"}
    外部图库反查不可用（403/TLS）→ **自建 ≥5k 样图入库**是检索覆盖率的决定因素，
    不是 embedding 决定的。
    """
    vec = vector_gateway()
    clip = get_embedder_clip()
    n = 0
    for seed in seeds:
        vec.upsert(COLL_LOGO, seed["logo_id"],
                   clip.embed_image(seed["image_path"], caption=seed.get("description", seed.get("brand", ""))),
                   {"brand": seed.get("brand", ""), "reg_no": seed.get("reg_no", ""),
                    "class": seed.get("class", "标识"), "region": seed.get("region", "CN")})
        n += 1
    vec.save_mock()
    logger.info("种子池入库 %d 条（R1：数据门禁优先于算法优化）", n)
    return n


def _update_fingerprints(element_id: str, fp_dino: str, fp_clip: str) -> None:
    s = NoFilterSession()
    try:
        row = s.get(Element, element_id)
        if row:
            row.dino_fingerprint, row.clip_fingerprint = fp_dino, fp_clip
            s.commit()
    except Exception:
        s.rollback()
    finally:
        s.close()
