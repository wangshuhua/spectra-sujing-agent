"""词账 · PG tsvector / ES（§5 第五账）。

专攻**水印编号 / EXIF stock-id / 图库 ID 的精确匹配** —— 这类"型号/编号"查询纯向量必翻车
（现网 WeKnora/RAGFlow 评测反复确认），所以它与向量账通过 RRF(k=60) 融合而不是加权平均。

后端：pg_tsvector（默认，零新组件）| es。未配 → 内存倒排 mock（真实做 token 匹配，不是假返回）。
"""
from __future__ import annotations

import logging
import re
from collections import defaultdict
from typing import Dict, List, Optional, Sequence, Tuple

from config import ES_HOSTS, ES_INDEX, KEYWORD_BACKEND

logger = logging.getLogger(__name__)

_TOKEN = re.compile(r"[A-Za-z0-9\u4e00-\u9fff]{2,}")


def tokenize(text: str) -> List[str]:
    """编号/域名友好切词：`GETTY-1234567` → ['getty','1234567','getty-1234567']。

    保留整体串是为了"水印编号精确匹配"不被切碎后误命中。
    """
    low = (text or "").lower()
    tokens = _TOKEN.findall(low)
    for m in re.findall(r"[a-z0-9]+[-_#/][a-z0-9]+", low):
        tokens.append(m)
    seen, out = set(), []
    for t in tokens:
        if t not in seen:
            seen.add(t)
            out.append(t)
    return out


class KeywordStore:
    def __init__(self) -> None:
        self.backend = KEYWORD_BACKEND
        self._index: Dict[str, Dict[str, int]] = defaultdict(dict)   # mock: token -> {doc_id: tf}
        self._docs: Dict[str, str] = {}
        if self.backend == "es" and ES_HOSTS:
            self._connect_es()
        elif self.backend == "es":
            logger.warning("KEYWORD_BACKEND=es 但 ES_HOSTS 未配 → 降级 pg_tsvector/mock")
            self.backend = "pg_tsvector"
        if self.backend == "pg_tsvector":
            logger.info("词账 = PG tsvector（零新组件；建表见 sql/001_init.sql 的 keyword_doc 表）")
        else:
            logger.info("词账 = 内存倒排 mock")

    def index(self, doc_id: str, text: str, meta: Optional[dict] = None) -> int:
        """写入一条可精确检索的文本（水印编号、EXIF、图库 ID、许可条款…）。返回 token 数。"""
        toks = tokenize(text)
        self._docs[doc_id] = text
        if self.backend == "es":
            self._es_index(doc_id, text, meta or {})
        elif self.backend == "pg_tsvector":
            self._pg_index(doc_id, text, meta or {})
        for t in toks:
            self._index[t][doc_id] = self._index[t].get(doc_id, 0) + 1
        return len(toks)

    def search(self, query: str, top_k: int = 20) -> List[Tuple[str, float]]:
        """BM25-ish 排序（mock 用 tf 归一；PG/ES 走原生算分）。返回有序 [(doc_id, score)]。"""
        toks = tokenize(query)
        if not toks:
            return []
        if self.backend == "es":
            return self._es_search(query, top_k)
        if self.backend == "pg_tsvector":
            hits = self._pg_search(toks, top_k)
            if hits:
                return hits
        scores: Dict[str, float] = defaultdict(float)
        n_docs = max(1, len(self._docs))
        for t in toks:
            postings = self._index.get(t, {})
            if not postings:
                continue
            idf = 1.0 + __import__("math").log(n_docs / (1 + len(postings)))
            for doc_id, tf in postings.items():
                scores[doc_id] += idf * (tf / (tf + 1.2))
        ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
        return ranked[:top_k]

    # -- PG tsvector ----------------------------------------------------
    def _pg_index(self, doc_id: str, text: str, meta: dict) -> None:
        from sqlalchemy import text as sqltext

        from database import NoFilterSession
        import json

        s = NoFilterSession()
        try:
            s.execute(
                sqltext(
                    "INSERT INTO keyword_doc(doc_id, body, ts, meta) "
                    "VALUES(:d,:b, to_tsvector('simple', :b), CAST(:m AS jsonb)) "
                    "ON CONFLICT (doc_id) DO UPDATE SET body=EXCLUDED.body, ts=EXCLUDED.ts, meta=EXCLUDED.meta"
                ),
                {"d": doc_id, "b": text, "m": json.dumps(meta, ensure_ascii=False, default=str)},
            )
            s.commit()
        except Exception as exc:
            s.rollback()
            logger.debug("词账 PG 写入跳过（未建表？见 sql/001_init.sql）：%s", exc)
        finally:
            s.close()

    def _pg_search(self, tokens: Sequence[str], top_k: int) -> List[Tuple[str, float]]:
        from sqlalchemy import text as sqltext

        from database import NoFilterSession

        q = " & ".join(f"'{t}'" for t in tokens)
        s = NoFilterSession()
        try:
            rows = s.execute(
                sqltext(
                    "SELECT doc_id, ts_rank(ts, plainto_tsquery('simple', :q)) AS score "
                    "FROM keyword_doc WHERE ts @@ plainto_tsquery('simple', :q) ORDER BY score DESC LIMIT :k"
                ),
                {"q": " ".join(tokens), "k": top_k},
            ).fetchall()
            return [(r[0], float(r[1])) for r in rows]
        except Exception as exc:
            logger.debug("词账 PG 查询跳过：%s", exc)
            return []
        finally:
            s.close()

    # -- ES -------------------------------------------------------------
    def _connect_es(self) -> None:
        try:
            from elasticsearch import Elasticsearch

            self._es = Elasticsearch(ES_HOSTS)
            self._es.ping()
            logger.info("ES 已连接：%s index=%s", ES_HOSTS, ES_INDEX)
        except Exception as exc:
            logger.warning("ES 连接失败(%s) → 降级内存倒排", exc)
            self.backend = "mock"

    def _es_index(self, doc_id: str, text: str, meta: dict) -> None:
        try:
            self._es.index(index=ES_INDEX, id=doc_id, body={"text": text, **meta})
        except Exception as exc:
            logger.debug("ES 写入失败：%s", exc)

    def _es_search(self, query: str, top_k: int) -> List[Tuple[str, float]]:
        try:
            resp = self._es.search(index=ES_INDEX, body={
                "size": top_k, "query": {"match": {"text": query}}})
            return [(h["_id"], float(h["_score"])) for h in resp["hits"]["hits"]]
        except Exception as exc:
            logger.debug("ES 查询失败：%s", exc)
            return []

    def status(self) -> dict:
        return {"backend": self.backend, "docs": len(self._docs), "tokens": len(self._index)}


_store: Optional[KeywordStore] = None


def keyword_store() -> KeywordStore:
    global _store
    if _store is None:
        _store = KeywordStore()
    return _store
