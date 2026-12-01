"""向量账 · Milvus 网关（§5.2）。

三种运行形态，接口一致：
1. 真连（`MILVUS_URI`/`MILVUS_HOST` 已配且可达）→ pymilvus MilvusClient；
2. **pgvector 兜底**（`VECTOR_BACKEND=pgvector`）→ 走 PG 的向量表，省一个组件（≤100 万条可用）；
3. 本地 mock（默认）→ numpy 暴力 cosine，向量落 `files/milvus_mock/*.npz`。

未配就不连外网、import 不报错（用户要求：连通性后议）。mock 也**真存向量、真算 cosine**，
这样"双路召回 + RRF + 灰色带"这些算法逻辑真的在被测试，只有底层索引是假的。
"""
from __future__ import annotations

import json
import logging
import threading
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

from config import (
    MILVUS_DB,
    MILVUS_HOST,
    MILVUS_MOCK_DIR,
    MILVUS_PORT,
    MILVUS_TOKEN,
    MILVUS_URI,
    VECTOR_BACKEND,
    VECTOR_DIM,
    VECTOR_METRIC,
)
from core.schema.milvus_collections import COLLECTIONS, INDEX_PARAMS, SEARCH_PARAMS

logger = logging.getLogger(__name__)


class VectorGateway:
    """统一向量读写：upsert / search / delete / count。"""

    def __init__(self, mock_root: str | Path | None = None) -> None:
        """``mock_root`` 仅供测试/离线脚本复现"新进程"口径；None 时走 MILVUS_MOCK_DIR。"""
        self.backend = VECTOR_BACKEND          # milvus | pgvector | mock
        self._lock = threading.RLock()
        self._mock: Dict[str, Dict[str, np.ndarray]] = {c: {} for c in COLLECTIONS}
        self._mock_meta: Dict[str, Dict[str, dict]] = {c: {} for c in COLLECTIONS}
        # pk → 该向量入库时是否带伪标记（第 dim+1 维）。索引里只存前 dim 维，
        # 判源信息必须**另存**，否则读回来无法分辨真伪，见 stored_vector_is_pseudo()。
        self._mock_pseudo: Dict[str, Dict[str, bool]] = {c: {} for c in COLLECTIONS}
        self._client = None
        self.mock_root = Path(mock_root) if mock_root is not None else Path(MILVUS_MOCK_DIR)

        if self.backend == "milvus":
            self._connect_milvus()
        elif self.backend == "pgvector":
            logger.info("向量账 = pgvector 兜底（1024d + hnsw 索引，建表见 sql/002_pgvector.sql）")
        else:
            self.mock_root.mkdir(parents=True, exist_ok=True)
            self._load_mock()
            logger.info("向量账 = 本地 mock（numpy cosine，%s）", self.mock_root)
        logger.info(
            "向量契约：dim=%d metric=%s index=%s M=%s efConstruction=%s search_ef=%s",
            VECTOR_DIM, VECTOR_METRIC, INDEX_PARAMS["index_type"],
            INDEX_PARAMS["params"]["M"], INDEX_PARAMS["params"]["efConstruction"],
            SEARCH_PARAMS["params"]["ef"],
        )

    # ------------------------------------------------------------------
    def _connect_milvus(self) -> None:
        try:
            from pymilvus import MilvusClient

            uri = MILVUS_URI or f"http://{MILVUS_HOST}:{MILVUS_PORT}"
            self._client = MilvusClient(uri=uri, token=MILVUS_TOKEN or None, db_name=MILVUS_DB)
            existing = set(self._client.list_collections())
            for name, spec in COLLECTIONS.items():
                if name not in existing:
                    self._create_collection(name, spec)
            for name in COLLECTIONS:
                self._client.load_collection(name)
            logger.info("Milvus 已连接：%s db=%s collections=%s", uri, MILVUS_DB, sorted(existing | set(COLLECTIONS)))
        except Exception as exc:
            logger.warning("Milvus 连接失败(%s) → 降级本地 mock。现网实例可达后再切回 MILVUS_URI。", exc)
            self.backend = "mock"
            self._client = None
            self.mock_root.mkdir(parents=True, exist_ok=True)

    def _create_collection(self, name: str, spec: dict) -> None:
        from pymilvus import DataType

        schema = self._client.create_schema(auto_id=False, enable_dynamic_field=True)
        for f in spec["fields"]:
            dtype = getattr(DataType, f["dtype"], DataType.VARCHAR)
            if dtype == DataType.FLOAT_VECTOR:
                schema.add_field(f["name"], dtype, dim=VECTOR_DIM, description=f.get("description", ""))
            elif dtype == DataType.VARCHAR:
                schema.add_field(
                    f["name"], dtype, max_length=f.get("max_length", 128),
                    is_primary=bool(f.get("is_primary")), description=f.get("description", ""),
                )
            else:
                schema.add_field(f["name"], dtype)
        index_params = self._client.prepare_index_params()
        index_params.add_index(
            field_name="emb", index_type=INDEX_PARAMS["index_type"],
            metric_type=INDEX_PARAMS["metric_type"], params=INDEX_PARAMS["params"],
        )
        self._client.create_collection(name, schema=schema, index_params=index_params,
                                       partition_key_field=(spec.get("partition_keys") or [None])[0])
        logger.info("已建 collection：%s（%s）", name, spec["note"])

    # ------------------------------------------------------------------
    def upsert(self, collection: str, pk: str, vector: Sequence[float], meta: Optional[dict] = None) -> str:
        raw = np.asarray(vector, dtype="float32")
        # 判源必须在**砍掉标记维之前**做：入库后向量只剩 dim 维，内容上无从分辨。
        is_pseudo = raw.shape[0] == VECTOR_DIM + 1
        vec = _as_contract_vector(raw, collection)
        vec = _normalize(vec)
        meta = dict(meta or {}, pseudo=is_pseudo)
        with self._lock:
            if self._client is not None:
                row = {"emb": vec.tolist(), **_milvus_row_fields(collection, pk, meta)}
                self._client.upsert(collection_name=collection, data=[row])
            elif self.backend == "pgvector":
                _pgvector_upsert(collection, pk, vec, meta)
            else:
                self._mock[collection][pk] = vec
                self._mock_meta[collection][pk] = meta
                self._mock_pseudo[collection][pk] = is_pseudo
        return pk

    def search(self, collection: str, vector: Sequence[float], top_k: int = 20,
               expr: str = "", filter_fn=None) -> List[dict]:
        """COSINE 检索；`expr` 为 Milvus 标量过滤表达式（mock 下用 filter_fn 兜底）。"""
        vec = _normalize(_as_contract_vector(vector, collection))
        with self._lock:
            if self._client is not None:
                res = self._client.search(
                    collection_name=collection, data=[vec.tolist()], limit=top_k,
                    filter=expr or "", search_params=SEARCH_PARAMS, output_fields=["*"],
                )
                hits = res[0] if res else []
                return [
                    {"id": h["id"], "score": float(h["distance"]),
                     "meta": {k: v for k, v in (h.get("entity") or {}).items() if k != "emb"}}
                    for h in hits
                ]
            if self.backend == "pgvector":
                return _pgvector_search(collection, vec, top_k, expr)
            store = self._mock[collection]
            metas = self._mock_meta[collection]
            items = [(pk, v) for pk, v in store.items() if filter_fn is None or filter_fn(metas.get(pk, {}))]
            if not items:
                return []
            pks = [p for p, _ in items]
            mat = np.stack([v for _, v in items])
            sims = mat @ vec                       # 归一化向量点积 = COSINE
            order = np.argsort(-sims)[:top_k]
            return [
                {"id": pks[i], "score": float(sims[i]), "meta": metas.get(pks[i], {})}
                for i in order
            ]

    def peek(self, collection: str, pk: str):
        """取已存的单条向量（用于判断"库里这条是伪向量还是真向量"）。取不到返回 None。

        刻意做成**尽力而为**：pgvector 分支失败也只返回 None，调用方据此退回
        "按配置开关判断"。这里抛异常会让检索主链路因为一次元数据探测而中断。
        """
        try:
            with self._lock:
                if self._client is not None:
                    res = self._client.get(
                        collection_name=collection, ids=[pk], output_fields=["emb"]
                    )
                    if not res:
                        return None
                    emb = res[0].get("emb")
                    return np.asarray(emb, dtype="float32") if emb is not None else None
                if self.backend == "pgvector":
                    from sqlalchemy import text

                    from database import NoFilterSession

                    s = NoFilterSession()
                    try:
                        row = s.execute(
                            text("SELECT emb FROM element_vector WHERE collection=:c AND pk=:p"),
                            {"c": collection, "p": pk},
                        ).fetchone()
                    finally:
                        s.close()
                    if not row or row[0] is None:
                        return None
                    raw = row[0]
                    if isinstance(raw, str):
                        raw = [float(x) for x in raw.strip("[]").split(",") if x != ""]
                    return np.asarray(raw, dtype="float32")
                return self._mock[collection].get(pk)
        except Exception as exc:  # pragma: no cover - 探测失败不阻断检索
            logger.debug("peek(%s,%s) 失败：%s", collection, pk, exc)
            return None

    def stored_vector_is_pseudo(self, collection: str, pk: str) -> Optional[bool]:
        """库里这条向量入库时**是否带伪标记**。None = 无法判定（未知/探测失败）。

        为什么不能只看 `peek()` 返回的向量内容：`upsert()` 只把前 dim 维写进索引，
        伪向量的第 dim+1 维标记落库时就被丢掉了，读回来永远正好 dim 维 ——
        单看内容**无法**分辨真伪。判源信息必须在写入时就地记账（mock：`_mock_pseudo`；
        Milvus / pgvector：`meta["pseudo"]` 标量字段）。
        这个区分是有代价的实测结论：`can_reuse_stub_query(peek(...))` 对真/伪
        一律返回 False，接真模型后查询走真值、库里若还躺着伪向量就全员不命中，
        现象又一次被归因成"模型召回差"。
        """
        try:
            with self._lock:
                if self.backend == "mock" and self._client is None:
                    if pk not in self._mock[collection]:
                        return None
                    return bool(self._mock_pseudo[collection].get(pk, False))
                if self._client is not None:
                    res = self._client.get(collection_name=collection, ids=[pk],
                                           output_fields=["emb", "pseudo"])
                    if not res:
                        return None
                    return bool(res[0].get("pseudo", False))
                from sqlalchemy import text

                from database import NoFilterSession

                s = NoFilterSession()
                try:
                    # 判源位存在 meta(jsonb) 里，不额外加列：省一次 DDL，
                    # 且 meta 已经在 search 的返回里，口径与 Milvus 动态字段一致。
                    row = s.execute(
                        text(r"SELECT meta->>'pseudo' FROM element_vector "
                             r"WHERE collection=:c AND pk=:p"),
                        {"c": collection, "p": pk},
                    ).fetchone()
                finally:
                    s.close()
                if row is None or row[0] is None:
                    return None
                return str(row[0]).lower() in ("true", "1")
        except Exception as exc:  # pragma: no cover - 探测失败不阻断检索
            logger.debug("stored_vector_is_pseudo(%s,%s) 失败：%s", collection, pk, exc)
            return None

    def delete(self, collection: str, pk: str) -> None:
        with self._lock:
            if self._client is not None:
                self._client.delete(collection_name=collection, filter=f'{_pk_name(collection)} == "{pk}"')
            elif self.backend == "pgvector":
                _pgvector_delete(collection, pk)
            else:
                self._mock[collection].pop(pk, None)
                self._mock_meta[collection].pop(pk, None)
                self._mock_pseudo[collection].pop(pk, None)

    def count(self, collection: str) -> int:
        with self._lock:
            if self._client is not None:
                try:
                    return int(self._client.get_collection_stats(collection).get("row_count", 0))
                except Exception:
                    return -1
            if self.backend == "pgvector":
                return _pgvector_count(collection)
            return len(self._mock[collection])

    def reconcile(self) -> Dict[str, int]:
        """每日对账：Milvus 计数 vs PG 期望（现网出现过 collections=0 空实例，"真写入了吗"必须可核对）。"""
        return {c: self.count(c) for c in COLLECTIONS}

    # -- mock 持久化 ----------------------------------------------------
    def save_mock(self) -> None:
        if self.backend != "mock":
            return
        self.mock_root.mkdir(parents=True, exist_ok=True)
        for coll, store in self._mock.items():
            if not store:
                continue
            # ★ meta 必须一起落盘。早前只存 pks/vecs/pseudo：
            #   brand / category / batch_id / source_domain / source_url 这些标量
            #   只在写入它的那个进程内存里活着，进程一退就没了。
            #   后果一：跨进程读（seed 脚本写入 → app 容器读取）拿到 meta={}，
            #         证据的"来源域名/可核对 URL/是否版权图库"全空，
            #         检索结果只剩 seed://<id>，法务无从核对；
            #   后果二：search 的 filter_fn 靠 meta 过滤（按 batch_id/category 检索）
            #         在重载后恒不命中 —— 静默返回空召回，看起来像"库里没数据"。
            #   真 Milvus / pgvector 后端把标量存在行里，没有这个问题，
            #   所以这个坑只在 mock 后端会暴露 —— 但演示与验证恰恰跑在 mock 上。
            metas = np.array(
                [json.dumps(self._mock_meta[coll].get(k, {}), ensure_ascii=False)
                 for k in store], dtype=object)
            np.savez_compressed(
                self.mock_root / f"{coll}.npz",
                pks=np.array(list(store.keys()), dtype=object),
                vecs=np.stack(list(store.values())),
                pseudo=np.array([self._mock_pseudo[coll].get(k, False) for k in store], dtype=bool),
                metas=metas,
            )

    def _load_mock(self) -> None:
        for coll in COLLECTIONS:
            fp = self.mock_root / f"{coll}.npz"
            if not fp.exists():
                continue
            try:
                with np.load(fp, allow_pickle=True) as data:
                    pks, vecs = list(data["pks"]), data["vecs"]
                    # 旧 npz 没有 pseudo 键：缺省按"伪"处理 —— 这份 mock 数据
                    # 本来就全是 stub 时期写的，宁可多算一次真值重算，
                    # 也不能把伪向量当真的复用（那才是真正的串味方向）。
                    pseudo = list(data["pseudo"]) if "pseudo" in data else [True] * len(pks)
                    metas = list(data["metas"]) if "metas" in data else [None] * len(pks)
                for pk, v, ps, mt in zip(pks, vecs, pseudo, metas):
                    self._mock[coll][str(pk)] = v
                    self._mock_pseudo[coll][str(pk)] = bool(ps)
                    if mt:
                        try:
                            self._mock_meta[coll][str(pk)] = json.loads(str(mt))
                        except Exception:      # noqa: BLE001  meta 坏了不影响向量可用
                            logger.warning("mock 标量 meta 解析失败 %s/%s", coll, pk)
                logger.info("载入 mock 向量：%s %d 条", coll, len(pks))
            except Exception as exc:
                logger.warning("mock 向量载入失败 %s: %s", fp, exc)

    def status(self) -> dict:
        return {
            "backend": self.backend,
            "dim": VECTOR_DIM,
            "metric": VECTOR_METRIC,
            "collections": {c: self.count(c) for c in COLLECTIONS},
        }


# ----------------------------------------------------------------------
def _as_contract_vector(vector, collection: str) -> np.ndarray:
    """把输入向量收敛到契约维度 1024（索引 schema 恒定，R8 维度锁不被绕过）。

    唯一放宽的是伪向量的 `dim+1` 标记维：那一维是"这条向量来自 stub"的来源标记，
    只在进程内判源用（`can_reuse_stub_query`），**不入库**、也不参与相似度。
    入库/检索都只取前 dim 维，所以真/伪两套向量共用同一张索引，切真模型时
    不需要重建 collection。其它任何长度仍然硬失败 —— 维度错配必须炸在写入侧，
    而不是静默截断后让检索结果不可解释。
    """
    vec = np.asarray(vector, dtype="float32")
    if vec.shape[0] == VECTOR_DIM + 1:
        return vec[:VECTOR_DIM]
    if vec.shape[0] != VECTOR_DIM:
        raise ValueError(f"{collection} 向量维度 {vec.shape[0]} != {VECTOR_DIM}（维度锁死，R8）")
    return vec


def _normalize(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v if n == 0 else (v / n).astype("float32")


def _pk_name(collection: str) -> str:
    return str(COLLECTIONS[collection]["pk"])


def _milvus_row_fields(collection: str, pk: str, meta: dict) -> dict:
    """只放 schema 声明过的标量，业务详情永远查 PG（§5.5）。"""
    allowed = {f["name"] for f in COLLECTIONS[collection]["fields"]}
    row = {_pk_name(collection): pk}
    for k, v in meta.items():
        if k in allowed and k != "emb":
            row[k] = v
    return row


# pgvector 兜底（≤100 万条完全可用，省一个组件）
def _pg_vector_str(vec: np.ndarray) -> str:
    return "[" + ",".join(f"{x:.6f}" for x in vec.tolist()) + "]"


def _pgvector_upsert(collection: str, pk: str, vec: np.ndarray, meta: dict) -> None:
    from sqlalchemy import text

    from database import NoFilterSession

    s = NoFilterSession()
    try:
        s.execute(
            text(
                "INSERT INTO element_vector(collection,pk,emb,meta) VALUES(:c,:p,CAST(:e AS vector),CAST(:m AS jsonb)) "
                "ON CONFLICT (collection,pk) DO UPDATE SET emb=EXCLUDED.emb, meta=EXCLUDED.meta"
            ),
            {"c": collection, "p": pk, "e": _pg_vector_str(vec), "m": _json(meta)},
        )
        s.commit()
    except Exception as exc:
        s.rollback()
        logger.warning("pgvector upsert 失败（未建扩展/表？见 sql/002_pgvector.sql）：%s", exc)
    finally:
        s.close()


def _pgvector_search(collection: str, vec: np.ndarray, top_k: int, expr: str) -> List[dict]:
    from sqlalchemy import text

    from database import NoFilterSession

    s = NoFilterSession()
    try:
        rows = s.execute(
            text(
                "SELECT pk, 1 - (emb <=> CAST(:e AS vector)) AS score, meta::text AS meta "
                "FROM element_vector WHERE collection=:c ORDER BY emb <=> CAST(:e AS vector) LIMIT :k"
            ),
            {"e": _pg_vector_str(vec), "c": collection, "k": top_k},
        ).fetchall()
        import json

        return [{"id": r[0], "score": float(r[1]), "meta": json.loads(r[2] or "{}")} for r in rows]
    except Exception as exc:
        logger.warning("pgvector search 失败：%s", exc)
        return []
    finally:
        s.close()


def _pgvector_delete(collection: str, pk: str) -> None:
    from sqlalchemy import text

    from database import NoFilterSession

    s = NoFilterSession()
    try:
        s.execute(text("DELETE FROM element_vector WHERE collection=:c AND pk=:p"), {"c": collection, "p": pk})
        s.commit()
    except Exception:
        s.rollback()
    finally:
        s.close()


def _pgvector_count(collection: str) -> int:
    from sqlalchemy import text

    from database import NoFilterSession

    s = NoFilterSession()
    try:
        return int(s.execute(
            text("SELECT count(*) FROM element_vector WHERE collection=:c"), {"c": collection}
        ).scalar() or 0)
    except Exception:
        return -1
    finally:
        s.close()


def _json(obj) -> str:
    import json

    return json.dumps(obj, ensure_ascii=False, default=str)


_gateway: Optional[VectorGateway] = None


def vector_gateway() -> VectorGateway:
    global _gateway
    if _gateway is None:
        _gateway = VectorGateway()
    return _gateway
