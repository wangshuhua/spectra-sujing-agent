"""L3 混合检索（§6）：先拆后搜 → 双路召回 → RRF → 几何校验 → 域名归类 → 组合打分。

        元素图层
         ├─ 全局支路  DINOv2(1024) ─┐
         │                          ├─ Milvus 两 collection 各取 top-K → RRF(k=60) 融合
         │            Chinese-CLIP ─┘
         │                              ↓
         │                        EfficientLoFTR 几何校验 → 内点数 / 几何一致率
         │                              ↓
         └─ 域名支路  候选 URL → 域名分类器{版权图库|社媒|新闻|其他}
                                      ↓
                最终分 = 检索相似度 × 几何一致率 + 元数据加分 + 水印加分
                                      ↓
                高/中/低 + Evidence 对象 + CSV；灰色带(0.70–0.90) → 交 Agent 换查法

为什么必须**双路而非加权**：合成图上的失败模式不同源 ——
DINOv2 栽在"字标仿冒/矢量重绘"，CLIP 栽在"改色/裁剪"；两路互补优于单路加权，且换单索引成本低。
词账（水印编号/EXIF stock-id/图库 ID 精确匹配）走 RRF 融合而非加权：纯向量对"型号/编号"必翻车。
"""
from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple

from config import (
    COLL_CLIP,
    COLL_DINO,
    COLL_LOGO,
    GEO_INLIER_MIN,
    GEO_MATCH_MIN,
    GRAY_BAND_HIGH,
    GRAY_BAND_LOW,
    METADATA_BONUS,
    RECALL_TOP_K,
    RISK_HIGH_TH,
    RISK_MID_TH,
    RRF_K,
    WATERMARK_BONUS,
)
from app.retrieval.library import REF_BATCH
from core.contracts import ElementLayer, Evidence, GeoCheck, RecallHit, RetrievalResult, RiskLevel
# 只在模块期绑定 get_matcher（几何校验不参与来源判据）；两个 embedder 工厂
# 改为调用时从 registry 取 —— 见 _query_vector 的说明。
from core.models.registry import get_matcher
from core.models.stub_ocr import classify_domain
from core.storage import keyword_store, llm_gateway, vector_gateway
from utils import element_crop_bbox, generate_id, resolve_element_pixels, rrf_fuse

logger = logging.getLogger(__name__)

# 底库参照分路：每塔取多少条 / 过滤表达式最多带多少个 id（mock 后端是纯 Python 求值，
# 27 条参照 × 2 塔的成本可忽略；上限只是防止底库将来涨到几千条时表达式失控）。
REFERENCE_TOP_K = 10
REFERENCE_POOL_MAX = 400


# =========================================================================
# ① 双路召回
# =========================================================================
def dual_recall(layer: ElementLayer, top_k: int = RECALL_TOP_K,
                expr: str = "") -> Tuple[List[RecallHit], List[RecallHit], int]:
    """DINOv2 路 + Chinese-CLIP 路各取 top-K。返回 (dino_hits, clip_hits, 比对次数)。"""
    vec = vector_gateway()
    dino_emb = _query_vector(layer, "dino")
    clip_emb = _query_vector(layer, "clip")

    raw_dino = vec.search(COLL_DINO, dino_emb, top_k=top_k, expr=expr)
    raw_clip = vec.search(COLL_CLIP, clip_emb, top_k=top_k, expr=expr)
    dino_hits = [RecallHit(element_id=h["id"], collection=COLL_DINO, score=h["score"],
                           rank=i + 1, meta=h.get("meta") or {}) for i, h in enumerate(raw_dino)]
    clip_hits = [RecallHit(element_id=h["id"], collection=COLL_CLIP, score=h["score"],
                           rank=i + 1, meta=h.get("meta") or {}) for i, h in enumerate(raw_clip)]
    # 比对次数如实上报（UI 显示"真查了"：示例 5 元素 × 4 库 = 20）
    return dino_hits, clip_hits, len(dino_hits) + len(clip_hits)


def reference_recall(layer: ElementLayer, seed_pool: Dict[str, ElementLayer],
                     top_k: int = REFERENCE_TOP_K) -> Tuple[List[RecallHit], List[RecallHit]]:
    """底库参照专用召回（与通用 top-K 分路）。

    ★ 为什么要分路，而不是"一起排然后希望真参照进 Top1"：
      库里有数百条**同一批合成 poster 拆出来的近重复元素**（97 个近重复簇），
      它们和真品牌参照内容几乎相同，RRF 之后把 27 条真参照全挤出前列 ——
      表现是"检索出了 400 条证据，可 392 条来源是 seed://<uuid>"。
      这不是模型能力问题：拿真品牌抠图当 query，21/21 Top1 精确命中
      `ref_brands:<brand>#eN`、cos=1.000（probe_qrepr.py 实测）。
      所以按候选身份分路取证，两路都如实保留，谁也不冒充谁。

    ★ 为什么在候选集上直接算 cos、而不是给 search() 传过滤表达式：
      mock 向量后端**静默忽略 expr**（已实测：带过滤与不带过滤返回同一批 id），
      传了等于没传，分路会退化成通用召回，且没有任何报错 —— 这类静默失效
      比抛异常危险得多。候选池只有 27 条，直接 peek 向量算点积最省、也最可验证。
      （真实 Milvus / pgvector 接上后仍然可以直接用 expr=batch_id=="ref_brands"，
        届时删掉本函数的本地算分分支即可，判据不变。）
    """
    import numpy as np

    ids = [i for i in seed_pool if i and i != layer.element_id]
    if not ids:
        return [], []
    vec = vector_gateway()
    out: List[List[RecallHit]] = []
    for coll, emb in ((COLL_DINO, _query_vector(layer, "dino")),
                      (COLL_CLIP, _query_vector(layer, "clip"))):
        q = np.asarray(emb, dtype="float32")
        qn = float(np.linalg.norm(q))
        scored = []
        for cid in ids:
            cand = vec.peek(coll, cid)
            if cand is None:
                continue        # 底库行没有向量（清理过/写失败）：不参与，不编造分数
            cand = np.asarray(cand, dtype="float32")
            cn = float(np.linalg.norm(cand))
            if cn <= 0:
                continue
            scored.append((float(q @ cand) / (qn * cn if qn > 0 else 1.0), cid))
        scored.sort(reverse=True)
        hits = [RecallHit(element_id=cid, collection=coll, score=sc, rank=i + 1,
                          meta=_ref_meta(layer, coll, cid, seed_pool))
                for i, (sc, cid) in enumerate(scored[:top_k])]
        out.append(hits)
    return out[0], out[1]


def _ref_meta(layer: ElementLayer, coll: str, cand_id: str,
              seed_pool: Dict[str, ElementLayer]) -> dict:
    """参照命中的 meta：把 ElementLayer 上的举证字段摊平成 dict（与向量库返回同形态）。

    下游 `_cand_field` 两种形态都读得到，这里再补一份是为了
    让 `by_id[cid].meta` 单独使用时（池被外部清空）也带得出来源。
    """
    ref = seed_pool.get(cand_id)
    if ref is None:
        return {}
    return {
        "brand": ref.brand, "source_url": str((ref.extra or {}).get("source_url", "")),
        "source_domain": ref.source_domain, "batch_id": ref.batch_id,
        "category": ref.category, "rgba_key": ref.rgba_key,
        "candidate_thumbnail_key": str((ref.extra or {}).get("candidate_thumbnail_key", "")),
        "is_copyright_stock": ref.is_copyright_stock, "is_reference": True,
    }


def keyword_recall(layer: ElementLayer, top_k: int = RECALL_TOP_K) -> List[Tuple[str, float]]:
    """词账支路：水印编号 / EXIF stock-id / 图库 ID 的精确匹配。"""
    kw = keyword_store()
    query = " ".join(x for x in (layer.watermark_no, layer.brand, layer.source_domain) if x)
    return kw.search(query, top_k) if query else []


# =========================================================================
# ② RRF 融合
# =========================================================================
def fuse_ranks(dino_hits: List[RecallHit], clip_hits: List[RecallHit],
               kw_hits: Optional[List[Tuple[str, float]]] = None) -> List[Tuple[str, float]]:
    """RRF(k=60)，三路（词账 + 双塔）。"""
    rankings = [[h.element_id for h in dino_hits], [h.element_id for h in clip_hits]]
    if kw_hits:
        rankings.append([doc_id for doc_id, _ in kw_hits])
    return rrf_fuse(rankings, k=RRF_K)


# =========================================================================
# ③ 几何校验 + ④ 域名归类 + ⑤ 融合打分
# =========================================================================
def _pixels_for(layer: Optional[ElementLayer], fallback: str) -> str:
    """几何校验的像素引用：与 embed 同一口径（先解析对象存储，拿不到才退回引用串）。

    stub matcher 只按字符串算指纹 → 传 key 也能跑；但接了真 LoFTR 之后，
    这里传进去的必须是**可读文件路径**，否则两侧几何分都来自"读图失败"。
    """
    if layer is not None and layer.rgba_key:
        try:
            return resolve_element_pixels(layer.rgba_key)
        except FileNotFoundError:
            # 候选来自外部底库（seed://）时产物可能不在本桶：退回引用串，
            # 让 matcher 自己决定"读不到就算不匹配"，不在这里中断整条检索
            return layer.rgba_key
    return fallback


def verify_geometry(query_layer: ElementLayer, candidate_layer: Optional[ElementLayer],
                    candidate_ref: str) -> GeoCheck:
    matcher = get_matcher()
    cand_ref = _pixels_for(candidate_layer, candidate_ref)
    res = matcher.match(_pixels_for(query_layer, query_layer.element_id), cand_ref,
                        crop_ratio_a=query_layer.crop_ratio,
                        crop_ratio_b=candidate_layer.crop_ratio if candidate_layer else 1.0)
    return GeoCheck(inlier_ratio=float(res["inlier_ratio"]), matches=int(res["matches"]),
                    backend=str(res.get("backend", "stub")))


def fusion_score(sim: float, geo: GeoCheck, meta_bonus: bool = False, watermark_hit: str = "") -> float:
    """最终分 = 检索相似度 × 几何一致率 + 元数据加分 + 水印加分（§6 原式）。"""
    score = sim * max(0.0, geo.inlier_ratio)
    if meta_bonus:
        score += METADATA_BONUS
    if watermark_hit:
        score += WATERMARK_BONUS
    return round(min(1.0, score), 6)


def classify_risk(score: float, geo: GeoCheck, category: str = "") -> RiskLevel:
    """三级判定 + 灰色带识别。几何不达标直接压到 low（构图相似 ≠ 同一张被裁过）。"""
    if geo.inlier_ratio < GEO_INLIER_MIN or geo.matches < GEO_MATCH_MIN:
        return "low"
    if GRAY_BAND_LOW <= score <= GRAY_BAND_HIGH:
        return "mid"          # 灰色带 → 交 Agent
    return "high" if score >= RISK_HIGH_TH else ("mid" if score >= RISK_MID_TH else "low")


def is_gray_band(score: float) -> bool:
    return GRAY_BAND_LOW <= score <= GRAY_BAND_HIGH


# =========================================================================
# 编排：一个元素的完整检索
# =========================================================================
def retrieve_element(layer: ElementLayer, seed_pool: Optional[Dict[str, ElementLayer]] = None,
                     enable_agent: bool = True, agent_budget_rounds: Optional[int] = None) -> RetrievalResult:
    seed_pool = seed_pool or {}
    self_hit = False
    dino_hits, clip_hits, n_dino_clip = dual_recall(layer)
    kw_hits = keyword_recall(layer)
    # 底库参照分路（见 reference_recall 的说明）：候选身份决定它该从哪条路来
    ref_dino, ref_clip = reference_recall(layer, seed_pool or {})
    ref_ids = {h.element_id for h in (ref_dino + ref_clip)}
    fused = fuse_ranks(dino_hits, clip_hits, kw_hits)
    fused_ref = rrf_fuse([[h.element_id for h in ref_dino],
                          [h.element_id for h in ref_clip]], k=RRF_K)
    by_id = {h.element_id: h for h in (dino_hits + clip_hits + ref_dino + ref_clip)}
    kw_ids = {d for d, _ in kw_hits}

    compare_count = n_dino_clip + len(kw_hits) + len(ref_dino) + len(ref_clip)
    evidences: List[Evidence] = []
    # 底库参照只从**参照路**出证据（两路都出会产出成对的重复证据，
    # 而且通用路那一条的 meta 里没有参照的 source_url/rgba_key，
    # 界面上就是"同一个品牌两条命中，一条有来源一条没有"）
    for cand_id, rrf_score in [x for x in fused if x[0] not in ref_ids] + fused_ref:
        # ★ 自查命中不是证据。刚入库的元素必然在库里，用自己的向量查自己
        #   恒得 cos=1.0 且排 rank1；它是"入库成功"的自检信号，不是"发现同源素材"。
        #   不排除的话每个元素的 Top1 都是自己，真正的外部候选被挤到 rank2 之后，
        #   演示界面上看到的就是"人人满分、却一条真来源都没有"。
        if cand_id == layer.element_id:
            self_hit = True
            continue        # 自查只说明"入库成功"，不产出证据
        hit = by_id.get(cand_id)
        # 词账命中的候选**可能不在双塔 top-K 里**（by_id 查不到 hit）——
        # 这正是词账支路的价值（水印编号精确匹配，向量召不出来）。
        # 此时候选元数据退化为空 dict，后面的 source_url/domain 都走兜底分支。
        cand_layer = seed_pool.get(cand_id) or (hit.meta if hit else {}) or {}
        # 向量库标量 meta 是候选身份的**兜底来源**（池外候选只有它）。
        # 底库参照在 seed_pool 里已经带了 source_url / rgba_key，优先级更高。
        if isinstance(cand_layer, dict) and hit is not None:
            cand_layer = {**(hit.meta or {}), **cand_layer}
        # 候选元数据在 dict / ElementLayer 两种形态下都要能取到
        # （底库参照走 ElementLayer，向量库标量兜底走 dict）——
        # 早前只判 isinstance(dict)，ElementLayer 形态的来源全被读成空串，
        # 于是每条证据的 source_url 都退化成 seed://<id>，看不见真实图库来源。
        cand_url = _cand_field(cand_layer, "source_url")
        cand_domain = _cand_field(cand_layer, "source_domain")
        # 候选缩略图：优先候选自己的像素产物 key（底库参照入库时写在 meta 上），
        # 退而求其次给 element:// 引用，由 /ui/thumb 解析。绝不给空串——
        # 空串在界面上就是"这一格没有图"，看起来像功能没做出来。
        cand_thumb = (_cand_field(cand_layer, "candidate_thumbnail_key")
                      or _cand_field(cand_layer, "element_rgba_key")
                      or f"element://{cand_id}")
        cand_brand = _cand_field(cand_layer, "brand")
        pool = fused_ref if cand_id in ref_ids else fused
        sim = _normalize_sim(rrf_score, pool)
        geo = verify_geometry(layer, _as_layer(cand_id, cand_layer), cand_id)
        # 域名归类只看候选的真实 URL（ElementLayer 形态藏在 extra 里，
        # 早前只判 dict.get 会让底库参照恒归到 "other/空域名"）
        dom = classify_domain(cand_url)
        watermark_hit = _watermark_hit(layer, cand_id, kw_ids)
        meta_bonus = bool(kw_ids & {cand_id, f"domain:{cand_id}", f"brand:{cand_id}"}) or \
            bool(str(_cand_field(cand_layer, "is_copyright_stock")).lower() in ("true", "1")) or \
            bool(dom["is_copyright_stock"])
        final = fusion_score(sim, geo, meta_bonus, watermark_hit)
        risk = classify_risk(final, geo, layer.category)
        evidences.append(Evidence(
            evidence_id=generate_id("ev_"), element_id=layer.element_id,
            source_url=cand_url or f"seed://{cand_id}",
            domain=str(dom["domain"]) or cand_domain,
            domain_type=dom["domain_type"],
            sim_global=round(sim, 6), geo_inlier_ratio=geo.inlier_ratio, feat_matches=geo.matches,
            watermark_hit=watermark_hit, exif_hit=str(cand_layer.get("exif_stock_id", "") if isinstance(cand_layer, dict) else ""),
            final_score=final, risk_level=risk,
            rationale=llm_gateway().rationale(layer.category, sim, geo.inlier_ratio, geo.matches,
                                              dom["domain_type"], watermark_hit),
            trace={"rrf": round(rrf_score, 6),
                   # 这个候选是在哪几路被召回的（如实举证"从哪个库查到的"）
                   "collections": sorted({h.collection for h in _hit_routes_of(cand_id, dino_hits, clip_hits)}),
                   "keyword_hit": cand_id in kw_ids,
                   # 冗余进 trace：CSV 导出以 trace 为唯一来源（§5.4 每列可落 CSV），
                   # 契约字段 candidate_thumbnail_key 仍保留给 UI 直接用。
                   "candidate_thumbnail_key": cand_thumb,
                   "is_reference": bool(isinstance(cand_layer, ElementLayer)
                                        and (cand_layer.extra or {}).get("reference")),
                   # 候选身份（UI 直接用它标"命中了哪个品牌的哪张参照图"）
                   "candidate_brand": cand_brand,
                   "candidate_element_id": cand_id},
            candidate_thumbnail_key=cand_thumb,
            candidate_brand=cand_brand,
        ))
        compare_count += 1     # 每个候选一次几何校验

    # 自查命中如实带出（agent / UI 可据此确认"链路真的查到过自己"，与召回质量无关）
    degenerate = _degenerate_check(dino_hits, clip_hits)
    if degenerate:
        # 向量退化（不同元素彼此 cos≈1.0）时，sim/最终分全部失真。
        # 与其让它看起来"全员高相似"，不如把失真如实标出来 —— 这条判据与
        # 像素产物来源无关，将来任何原因导致的塌缩都会在这里现形。
        logger.warning("检索相似度失真 element=%s：%s", layer.element_id, degenerate)
    for ev in evidences:
        trace = dict(ev.trace or {})
        trace["vector_degenerate"] = degenerate
        ev.trace = trace

    # 底库参照放前面：界面按这个顺序渲染，"比中了权利方哪张参照图"必须第一眼看到。
    # （近重复的库内元素靠 final_score 会挤在前面，把身份相同的排一起比"像不像"更重要。）
    evidences.sort(key=lambda e: (not bool(e.trace.get("is_reference")), -e.final_score))
    # ★ 判级基准取**全场最高分**，不是排序后的第一条：
    #   evidences 现在按候选身份排序（底库参照优先，为了界面观感）。
    #   若用 evidences[0] 当 best，"参照命中 0.05 分 + 近重复 0.92 分"会被
    #   当成没有风险，等于让展示顺序改了判级口径 —— 排序是观感，判级是事实。
    best = max(evidences, key=lambda e: e.final_score, default=None)
    gray = bool(best and is_gray_band(best.final_score))

    result = RetrievalResult(
        element_id=layer.element_id, hits=evidences, compare_count=compare_count,
        in_gray_band=gray,
        extra={"self_hit": self_hit,
               "candidates_compared": len(evidences),
               "recall_total": len({h.element_id for h in dino_hits + clip_hits})},
    )
    # 灰色带 → 交 Agent 换查法（≤3 轮 / ≤15s / 全留痕；禁用时降级转人工）
    if gray and enable_agent:
        from app.agent.orchestrator import run_agent_for_element

        result = run_agent_for_element(layer, result, seed_pool=seed_pool,
                                       max_rounds=agent_budget_rounds)
    return result


def retrieve_batch(layers: List[ElementLayer], seed_pool: Optional[Dict[str, ElementLayer]] = None,
                   enable_agent: bool = True) -> List[RetrievalResult]:
    return [retrieve_element(l, seed_pool, enable_agent) for l in layers]


# ---------------------------------------------------------------------------
def _query_vector(layer: ElementLayer, which: str) -> List[float]:
    """查询向量。

    判据只有一个：**库里那条向量本身是真是伪**。
    开关是运行时的，库是历史的 —— 只看开关（或只看 layer 上有没有指纹）会在
    "stub 入库 → 接真模型"的切换期拿真向量去查伪向量（相似度恒 ~0），
    表现为"换了真模型后全员不命中"，几乎必然被误判成模型召回能力差。
    库里是真值 → 必须重算；库里是伪值 → 才允许复用伪指纹（这是链路冒烟自查 top1 的前提）。
    """
    # 全部**调用时**导入：这三个名字决定"用真值还是复用伪指纹"，
    # 一旦在模块期 `from x import y` 绑成模块全局，运行期改配置/打补丁都不生效
    # （本轮就因此白跑一轮：monkeypatch config 后 _query_vector 仍旧走老分支）。
    from core.models import registry
    from core.models.base import can_reuse_stub_query, pseudo_vector
    from config import VECTOR_DIM, is_real_capability
    from core.storage import vector_gateway

    key = "embed_dino" if which == "dino" else "embed_clip"
    collection = COLL_DINO if which == "dino" else COLL_CLIP
    # 能不能复用伪指纹当查询向量，取决于**库里那条向量是不是伪的**，而不是本次开关状态：
    # 开关是运行时的，库是历史的。只看开关会在"stub 入库 → 接真模型"的切换期
    # 拿真向量去查伪向量（相似度 ~0，表现为全员不命中），或反向拿伪向量查真向量。
    gateway = vector_gateway()
    # 首选**落库时记下的判源位**：emb 里恒只有 dim 维，向量内容本身判不出真伪
    # （can_reuse_stub_query 只对进程内的伪向量有效，对从库里读回来的恒为 False）。
    stored_pseudo = gateway.stored_vector_is_pseudo(collection, layer.element_id)
    if stored_pseudo is None:
        # 判不了源（pk 不存在 / 后端没这个字段 / 探测失败）→ 退回配置开关，
        # 并在结果里留痕：这是"降级判定"，不是"确认库里是真值"。
        stored = gateway.peek(collection, layer.element_id)
        stored_pseudo = (stored is not None and can_reuse_stub_query(stored)) or (
            is_real_capability(key) is False and bool(
                layer.dino_fingerprint if which == "dino" else layer.clip_fingerprint))
    stored_is_pseudo = bool(stored_pseudo)

    if which == "dino":
        if stored_is_pseudo:
            return pseudo_vector(layer.dino_fingerprint, VECTOR_DIM)
        return registry.get_embedder_dino().embed_image(
            # 像素路径**只在真要送模型时**解析：库里是伪向量时上面已经返回了，
            # 此时元素产物是否存在与本次查询无关（早先无条件解析会让
            # "复用伪指纹"这条分支被产物缺失连带炸掉，掩盖真正的判源问题）
            resolve_element_pixels(layer.rgba_key),
            # 子图坐标系（见 utils.element_crop_bbox）：rgba_key 指向裁切后的子图，
            # 原图 bbox 递进去会裁到图外 → 400 → 该元素这一路召回直接没了
            element_crop_bbox(layer.rgba_key,
                              (layer.bbox.x, layer.bbox.y, layer.bbox.w, layer.bbox.h)))
    if stored_is_pseudo:
        return pseudo_vector(layer.clip_fingerprint, VECTOR_DIM)
    # CLIP 路不传 bbox：入库侧对子图取满幅，这里同样整幅编码（两侧口径必须一致，
    # 否则"查询向量裁一半、库向量整幅"，相似度莫名其妙偏低）
    return registry.get_embedder_clip().embed_image(resolve_element_pixels(layer.rgba_key),
                                           caption=layer.description or layer.ocr_text)


def _normalize_sim(rrf_score: float, fused: List[Tuple[str, float]]) -> float:
    """RRF 分是相对量 → 用同批最大值归一到 [0,1] 当作"检索相似度"。"""
    top = max((s for _, s in fused), default=0.0)
    return (rrf_score / top) if top > 0 else 0.0


DEGENERATE_SATURATION = 5
DEGENERATE_SPREAD = 0.02

def _degenerate_check(*hit_groups: List[RecallHit]) -> str:
    """召回分数塌缩检测：候选分数**彼此**挤在一起 → 向量退化（相似度不携带信息）。

    触发过的真实事故：stub 分割把元素子图涂成纯色，真双塔下所有元素 cos=1.0，
    检索结果"全员满分"，看着像功能通了，其实什么都没判出来。

    ★ 判据必须是"分数之间的极差"，不是"分数离 1.0 有多近"：
      同一张海报重复入库会产生**字节完全相同**的元素子图，彼此 cos=1.0 ——
      那是正确的重复检出，不是退化。（第一版按"全>=0.999"判，
      把这种正常情形误报成"相似度失真"，反而把可信的结果打上失真标签。）
    返回 "" 表示正常，否则返回可展示的说明。
    """
    scores = [h.score for g in hit_groups for h in g]
    if len(scores) < DEGENERATE_SATURATION:
        return ""
    spread = max(scores) - min(scores)
    if spread < DEGENERATE_SPREAD:
        return (f"双塔召回分数塌缩（{len(scores)} 个候选极差仅 {spread:.4f}）："
                "疑似元素子图不含真实像素（纯色/空白），相似度不可用")
    return ""


def _cand_field(cand_layer, name: str) -> str:
    """候选元数据字段：dict 与 ElementLayer 两种形态统一取值（取不到给 ""）。"""
    if isinstance(cand_layer, dict):
        return str(cand_layer.get(name, "") or "")
    if isinstance(cand_layer, ElementLayer):
        # extra 里放的是"不在 ElementLayer 契约字段上、但举证要用"的信息
        # （真实来源 URL、候选缩略图 key）。先查 extra，再查字段。
        from_extra = str((cand_layer.extra or {}).get(name, "") or "")
        if from_extra:
            return from_extra
        if name == "element_rgba_key":
            return str(cand_layer.rgba_key or "")
        return str(getattr(cand_layer, name, "") or "")
    return ""


def _as_layer(cand_id: str, meta) -> Optional[ElementLayer]:
    if isinstance(meta, ElementLayer):
        return meta
    return None


def _hit_routes_of(cand_id: str, dino_hits: List[RecallHit],
                   clip_hits: List[RecallHit]) -> List[RecallHit]:
    """候选来自哪几路召回（同一候选常被双路同时命中 → 这就是 RRF 排名靠前的原因）。"""
    return [h for h in (dino_hits + clip_hits) if h.element_id == cand_id]


def _watermark_hit(layer: ElementLayer, cand_id: str, kw_ids: set) -> str:
    if not layer.watermark_no:
        return ""
    return layer.watermark_no if f"wm:{cand_id}" in kw_ids or cand_id in kw_ids else ""
