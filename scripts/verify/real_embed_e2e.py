# -*- coding: utf-8 -*-
"""业务链路真值验证：真实元素切图 → app.embed.embed_elements（真双塔）→ 向量库 → 检索排序。

在 153 上跑（spectra-embed:e2e 镜像，代码只读，SQLite 落 /root/sw/uoc_out）：
  docker run --rm --network host -v /root/sw:/root/sw -e SPECTRA_OUT=/root/sw/uoc_out \
    spectra-embed:e2e python /root/sw/probe/scripts/verify/real_embed_e2e.py
关注点不再是"链路通不通"，而是**分数是否有语义**：
  - 同品牌同名元素跨素材名次是否靠前
  - 真向量入库后 _query_vector 不再走伪指纹（否则检索必然 0 命中）
向量库用 mock 后端（内存 np），与 Milvus 同为 COSINE 语义，先把"分数语义"这一层验干净。
"""
import json, os, shutil, sys
os.environ["EMBED_BASE"] = "http://127.0.0.1:8092"
os.environ["EMBED_USE_REAL"] = "true"
os.environ["VECTOR_BACKEND"] = "mock"
# 每次跑用**独立的空库/空 mock 目录**：上一轮 / 别的调试脚本留在同一个
# SQLite 与 milvus_mock 里的向量会被本次检索命中，Top1 于是落在
# `dbg_nike_e1` 这种历史键上 —— 看起来是模型召回差，其实是脏库。
# 真值验证必须自证"库里的东西全是我这次写的"。
# 顺带解决：容器里代码目录只读，SQLite/mock 必须落在挂载出来的可写目录，
# 否则 init_db 建表就报 "unable to open database file"。
RUN = "/root/sw/uoc_out/real_e2e_run"
shutil.rmtree(RUN, ignore_errors=True)
os.makedirs(RUN, exist_ok=True)
os.environ["SQLITE_FALLBACK"] = RUN + "/e2e.sqlite3"
os.environ["MILVUS_MOCK_DIR"] = RUN + "/milvus_mock"
sys.path.insert(0, "/root/sw/probe")
import numpy as np
from core.contracts import ElementLayer, BBox
from config import COLL_DINO, COLL_CLIP

A = "/root/sw/assets"
BR = ["nike", "starbucks", "cocacola"]
E = lambda b, i: f"{A}/decompose/dec_{b}_e{i}.png"

# 直接构造 ElementLayer（跳过 decompose，聚焦 embed + retrieve 这一段真值）
layers = []
for b in BR:
    for i in range(1, 8):
        if not os.path.exists(E(b, i)):
            continue
        layers.append(ElementLayer(
            element_id=f"{b}_e{i}", asset_id=f"poster_{b}", batch_id="real_e2e",
            category={1: "标识", 2: "水印文字", 3: "水印文字", 4: "商品", 5: "背景图", 6: "标识", 7: "标识"}[i],
            brand=b, bbox=BBox(x=0, y=0, w=100, h=100),
            rgba_key=E(b, i), source_path="text", crop_ratio=0.1))
print("构造元素:", len(layers))

from database import init_db
from app.embed.service import embed_elements, ensure_model_registry
# 本地建表 + 注册 model_ver：embed_elements 会按 model_ver 决定幂等指纹里的模型版本，
# 真值验证必须让它读到**真实版本号**，否则指纹口径与生产不一致。
init_db()
ensure_model_registry()
counts = embed_elements(layers)
print("入库计数:", counts)

vec = __import__("core.storage", fromlist=["vector_gateway"]).vector_gateway()
print("向量后端:", vec.backend)

# 用真实客户端算 query，检索同库
from app.retrieval.service import _query_vector
from core.models.base import pseudo_vector
from config import VECTOR_DIM

q = [l for l in layers if l.element_id == "nike_e1"][0]
qv = _query_vector(q, "dino")
# 关键断言：真模式下查询向量**不能**等于伪指纹向量
pseudo = pseudo_vector(q.dino_fingerprint, VECTOR_DIM) if q.dino_fingerprint else None
is_pseudo = pseudo is not None and float(np.dot(qv, pseudo)) > 0.999
print("[%s] 查询向量为真值（非伪指纹复用）" % ("FAIL" if is_pseudo else "PASS"))
res = vec.search(COLL_DINO, qv, top_k=8)
print("DINOv2 检索 top8（query=nike_e1 切图）:")
# 命中键名是 "id"（VectorGateway.search 的统一契约，三后端一致），不是 "pk"。
# 早前这里写 item["pk"] 直接 KeyError，把"检索其实已经通了"掩盖成脚本崩溃。
for item in res:
    print("   ", item["id"], round(float(item.get("score", 0)), 4))
top1 = res[0]["id"] if res else None

res_c = vec.search(COLL_CLIP, _query_vector(q, "clip"), top_k=8)
print("CLIP 检索 top5:", [(i["id"], round(float(i["score"]), 4)) for i in res_c[:5]])

# 中文文本 → 元素（真·文搜图，走 CLIP 文本塔）
from core.models.registry import get_embedder_clip
tv = get_embedder_clip().embed_text("耐克标志")
rt = vec.search(COLL_CLIP, tv, top_k=5)
print("中文「耐克标志」→ CLIP 库 top5:", [(i["id"], round(float(i["score"]), 4)) for i in rt])

ok1 = top1 == "nike_e1"; ok2 = bool(rt) and rt[0]["id"] == "nike_e1"
print(f"\n[{ 'PASS' if ok1 else 'FAIL'}] 图搜图 Top1 = {top1}")
print(f"[{ 'PASS' if ok2 else 'FAIL'}] 文搜图 Top1 = {rt[0]['id'] if rt else None}")
json.dump({"counts": counts, "img_top1": top1, "img_top8": res[:8],
           "txt_top5": rt[:5], "query_is_real": not is_pseudo,
           "img_pass": bool(ok1), "txt_pass": bool(ok2)},
          open("/root/sw/uoc_out/real_embed_e2e.json", "w"), ensure_ascii=False, indent=2, default=str)
print("[写出] /root/sw/uoc_out/real_embed_e2e.json")
