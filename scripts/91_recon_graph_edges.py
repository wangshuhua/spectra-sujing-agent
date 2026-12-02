"""图谱边回填（设计过但从未落地的两类边：SAME_ORIGIN / LICENSE_GAP）。

为什么需要"回填"这一步：
  建图发生在 `write_element_graph`，而元素向量是在 `embed_elements` 里 upsert 后
  才 `save_mock()` 落盘的。mock 向量后端把标量 meta 一起写进 npz，
  **新进程**才读得回来。于是链路里 `_link_same_origin()` 跑的那一刻，
  它要查的那批候选（历史批次元素）在内存里 meta 是空的 →
  `if not other_batch: continue` 恒成立 → 一条 SAME_ORIGIN 都不建，且不报错。
  真 Milvus / pgvector 没有这个时序问题（标量随行存储）。
  这里用一个独立进程（npz 已从磁盘载全 meta）按**同一判据**补算一次。

判据与 app/graph/writer.py::_link_same_origin 完全一致：
  同集合回查 top_k → batch_id 不同 → COSINE ≥ RISK_HIGH_TH → 连边。
LICENSE_GAP：元素同时挂了 editorial-only（news/RM）来源与可商用来源
  → 该许可不覆盖商用用途，登记缺口，供「许可范围缺口」推理直接消费。

用法：docker exec -w /app spectra-app python scripts/91_recon_graph_edges.py [--apply] [--limit N]
"""
from __future__ import annotations

import argparse
import json
import time
from typing import Dict, List, Tuple

from sqlalchemy import text

from config import COLL_DINO, RISK_HIGH_TH
from core.storage import graph_gateway
from core.storage.milvus_client import vector_gateway as VG
from database import NoFilterSession

RECON_BY = "scripts/91_recon_graph_edges.py"


def _prov(run_id: str) -> dict:
    return {"kg_task_id": run_id, "kg_run_id": run_id,
            "created_ts": int(time.time()), "recon_by": RECON_BY}


def _stored_vector(v, eid: str):
    """取**库里已落盘**的那条向量（与当初入库同一口径）。

    ★ 这里刻意不走 `app.retrieval.service._query_vector`：那条路会按判源结果
      决定是否重算，而重算要元素像素产物在场。回填的是历史批次元素，
      产物可能已被裁存清理带走，但**向量一定在库里**（npz 里有 emb 就有 meta）。
      同源是"同一份像素出现过两次"的事实，用历史向量比重新编码一次更严谨：
      重新编码会把"入库当时的模型版本"这个变量混进来。
    """
    store = v._mock.get(COLL_DINO) or {}          # noqa: SLF001 同进程读账
    vec = store.get(eid)
    return None if vec is None else list(vec)


class ElementIndex:
    """把向量 meta 里的**内容键**翻译成库里真实存在的 element_id。

    ★ 为什么不能直接拿 `element_rgba_key`（形如 `<batch>/<eid>/rgba.png`）当图节点 id：
      那样写出来的 SAME_ORIGIN 边，对端在 UI 里解析不出像素 ——
      `drawGraph` 对 Element 节点用的是 `/ui/image?element_id=<id>`，
      传一个路径串进去只会拿到一段错误 JSON，**画布上是个空心圆**。
      用户明确要求"图谱上必须是实际品牌图像，不要数字/占位"，
      所以边必须落在**能在 element 表里查到的 element_id** 上。

    ★ 为什么又必须做一层"内容收敛"：
      同一张 logo 被我们反复上传，散在十几个测试批次里，向量 cos=1.0。
      若按 element_id 两两连边，边数按重复份数平方膨胀，
      "跨批次同源"这一屏会全是自测噪声，看不出真实复用。
      折中：每个内容键选**一个代表 element_id**（最新那条，像素一定在），
      既收敛膨胀，又保证对端可渲染。
    """

    def __init__(self, session) -> None:
        self._by_rgba: Dict[str, str] = {}      # rgba_key -> 代表 element_id
        self._best_ts: Dict[str, object] = {}   # rgba_key -> 代表那条的时间
        self._rgba_of: Dict[str, str] = {}      # element_id -> rgba_key
        self._eid_batch: Dict[str, str] = {}    # element_id -> batch_id
        for eid, rgba, batch, ts in session.execute(text(
                "SELECT element_id, rgba_key, batch_id, created_at FROM element")):
            if not eid:
                continue
            self._eid_batch[str(eid)] = str(batch or "")
            if not rgba:
                continue
            rgba = str(rgba)
            # 同一份像素可能对应多行（重复入库）→ 取时间最新的那条做代表
            if rgba not in self._by_rgba or (ts or 0) >= (self._best_ts.get(rgba) or 0):
                self._by_rgba[rgba] = str(eid)
                self._best_ts[rgba] = ts or 0
            self._rgba_of[str(eid)] = rgba

    def representative(self, eid: str, meta: dict) -> str:
        """返回可用于建边的 element_id；解析不出就退回原 eid（至少是可渲染的 id）。"""
        rgba = str(meta.get("element_rgba_key") or "") or self._rgba_of.get(eid, "")
        return self._by_rgba.get(rgba, eid)

    def batch_of(self, eid: str, meta: dict) -> str:
        return str(meta.get("batch_id") or self._eid_batch.get(eid, ""))


def _canon_key(eid: str, meta: dict, index: "ElementIndex | None" = None) -> str:
    """同源边目标节点 id：**必须是可渲染的 element_id**（详见 ElementIndex）。"""
    if index is None:
        return eid
    return index.representative(eid, meta)


def rebuild_same_origin(g, dry_run: bool, limit: int, max_per_element: int,
                        index=None) -> Tuple[int, int, List[dict]]:
    """回填跨批次同源边。

    `index` = ElementIndex（内容键→真实 element_id）。缺省时**不做内容收敛**，
    目标仍用向量命中的 element_id：语义正确，只是重复上传会让边数偏多。
    """
    v = VG()
    metas: Dict[str, dict] = v._mock_meta.get(COLL_DINO, {})
    prov = _prov("recon_so")
    scanned = created = 0
    samples: List[dict] = []
    for eid, meta in sorted(metas.items(), key=lambda kv: -int(kv[1].get("created_ts") or 0)):
        own = str(meta.get("batch_id", "")) or (index.batch_of(eid, meta) if index else "")
        if not own or eid not in v._mock[COLL_DINO]:
            continue
        scanned += 1
        if scanned > limit:
            break
        qv = _stored_vector(v, eid)
        if qv is None:
            continue
        hits = v.search(COLL_DINO, qv, top_k=20)
        own_key = _canon_key(eid, meta, index)
        linked_targets = set()
        for hit in hits:
            other = hit.get("meta") or {}
            ob = str(other.get("batch_id", "")) or (index.batch_of(str(hit["id"]), other) if index else "")
            if not ob or ob == own or float(hit["score"]) < RISK_HIGH_TH:
                continue
            target = _canon_key(str(hit["id"]), other, index)
            if target == own_key or target in linked_targets:
                continue
            linked_targets.add(target)
            if len(linked_targets) > max_per_element:
                break
            created += 1
            if len(samples) < 8:
                samples.append({"element_id": eid, "batch_id": own,
                                "category": meta.get("category"),
                                "brand": other.get("brand") or meta.get("brand"),
                                "same_origin_element_id": target,
                                "same_origin_batch_id": ob,
                                "sim": round(float(hit["score"]), 4)})
            if not dry_run:
                g.upsert_node("Element", target, {
                    "element_id": target, "category": other.get("category") or "背景图",
                    "asset_id": "", "object_key": target,
                    "vector_ref": f"{COLL_DINO}:{target}",
                    "brand": str(other.get("brand") or ""), "conf": 0.0,
                    "risk_level": "unknown", "batch_id": ob, **prov})
                g.upsert_edge("SAME_ORIGIN", eid, target,
                              dict(prov, sim=round(float(hit["score"]), 4),
                                   batch_id=own, same_origin_batch_id=ob))
    return scanned, created, samples


def _require_gateway_api(g) -> None:
    """网关必须提供 iter_nodes —— 缺它说明**跑在旧镜像里**。

    153 上踩过：脚本 scp 进容器直接跑，而容器 /app 是镜像里 COPY 的旧代码，
    于是新脚本调不到新网关方法。这里显式炸掉，而不是退化成裸 SQL 扫 kg_node
    （裸 SQL 在 mock 后端读到 0 行，又会造出一个"没有缺口"的假结论）。
    """
    if not hasattr(g, "iter_nodes"):
        raise RuntimeError(
            "graph_gateway 缺少 iter_nodes —— 当前容器内是旧版本代码。"
            "请先重建 spectra-app 镜像再跑回填，别用裸 SQL 绕过去。")


def rebuild_license_gap(g, dry_run: bool) -> Tuple[int, List[dict]]:
    """许可范围缺口 —— **只登记真实观察到的缺口，绝不凭空造覆盖声明**。

    为什么不能照字面理解成"许可不覆盖商用用途"：
      现网没接版权图库的许可条款接口（`R1` 外部反查不可用），License 节点上的
      scope/license_type 只是**按域名类型推的先验**（见 app/graph/writer.py
      `_license_key`/`_license_type`：copyright_stock→RF、news→RM-editorial、
      其余→unknown）。先验里没有"该许可明确**不授予**某用途"这条信息 ——
      凭空写 uncovered_scope 等于给法务看一条编造的证据。

    当前库里真实成立的缺口只有一种，而且它是硬事实：
      来源挂的是 `License:unknown`（license_type=unknown / scope=unknown）
      但同一元素被本链路判为**商用投放素材**（风险口径按商用算）。
      → 商用用途的许可范围**未经确认**，这正是需求里"须人工复核"的对象。
    每条边都带上证据（来源 key、证据里可核对的 URL），不做任何推断性表述。
    """
    _require_gateway_api(g)
    prov = _prov("recon_lg")
    # 走网关列账，不裸 SQL 扫 kg_node：那样 mock 后端会静默读到 0 行，
    # "0 条缺口"就成了"读错账"的伪装结论。
    unknown_lics = [str(n.get("id") or n.get("license_key") or "")
                    for n in g.iter_nodes("License")
                    if str(n.get("license_type", "")).lower() == "unknown"]
    unknown_lics = [x for x in unknown_lics if x]
    if not unknown_lics:
        return 0, []
    srcs: List[str] = []
    for lic in unknown_lics:
        # RESTRICTED_BY 是 Source→License，从许可侧看是入边
        srcs += [str(nb["id"]) for nb in g.neighbors("License", lic, "RESTRICTED_BY", direction="in")]
    created = 0
    samples: List[dict] = []
    target = "license:unconfirmed-commercial"
    if not dry_run:
        node = g.upsert_node("License", target, {
            "license_key": target, "license_type": "UNKNOWN",
            "scope": "unconfirmed", "is_editorial_only": False, "territory": "CN",
            "note": "来源为已登记的真实 URL 但域名不在已知许可口径表内 → "
                    "商用用途授权范围未经确认，须人工/法务复核（系统不推断授予范围）", **prov})
        got = g.get_node("License", target) or {}
        if not got.get("note"):
            # note 被 schema 核对剥掉 → 缺口节点只剩结论没有依据，宁可不写
            raise RuntimeError("License.note 未落库：请先在 core/schema/graph_schema.py 登记该属性，"
                               "否则许可缺口节点无法向法务交代推导口径")
    for src in sorted(set(srcs)):
        node = g.get_node("Source", src) or {}
        url = str(node.get("source_url") or "")
        # `seed://<element_id>` 是我们自己库里的占位 id，法务点不开、也不构成
        # "一次真实的商用来源"。拿它凑缺口数量就是注水，直接跳过。
        if not url.startswith(("http://", "https://")):
            continue
        created += 1
        if len(samples) < 8:
            samples.append({"source_key": src,
                            "source_url": node.get("source_url"),
                            "domain": node.get("domain"),
                            "domain_type": node.get("domain_type"),
                            "gap_kind": "unconfirmed_license_scope_for_commercial_use"})
        if not dry_run:
            g.upsert_edge("LICENSE_GAP", src, target,
                          dict(prov, gap_kind="unconfirmed_license_scope_for_commercial_use",
                               unresolved=True, source_url=url[:300]))
    return created, samples


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true", help="真的写图（缺省只 dry-run 统计）")
    ap.add_argument("--limit", type=int, default=400, help="SAME_ORIGIN 最多扫多少个元素")
    ap.add_argument("--max-per-element", type=int, default=6,
                    help="单个元素最多连几条同源边（防近重复膨胀）")
    args = ap.parse_args()

    g = graph_gateway()
    s = NoFilterSession()
    try:
        index = ElementIndex(s)
        scanned, so, so_samples = rebuild_same_origin(g, not args.apply, args.limit,
                                                      args.max_per_element, index)
    finally:
        s.close()
    lg, lg_samples = rebuild_license_gap(g, not args.apply)

    # 交付前自检：同源对端若解析不出像素，这一屏在界面上就是空心圆 —— 等于没做。
    unresolvable = [x["same_origin_element_id"] for x in so_samples
                    if not str(x["same_origin_element_id"]).startswith("e_")]

    out = {"apply": args.apply, "graph_backend": g.backend,
           "unresolvable_targets": unresolvable,
           "same_origin": {"scanned_elements": scanned, "edges": so, "samples": so_samples},
           "license_gap": {"edges": lg, "samples": lg_samples}}
    print(json.dumps(out, ensure_ascii=False, indent=1))

    s = NoFilterSession()
    try:
        rows = list(s.execute(text("SELECT type, count(*) FROM kg_edge GROUP BY type")))
        print("\n回填后 kg_edge 分布：")
        for t, c in sorted(rows, key=lambda r: -r[1]):
            print(f"  {t:16s} {c}")
    finally:
        s.close()


if __name__ == "__main__":
    main()
