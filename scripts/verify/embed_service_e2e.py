# -*- coding: utf-8 -*-
"""spectra-embed 服务端到端验证：走 HTTP 契约，不 import 模型代码。
断言：维度 1024 / 已归一化 / 同图幂等 / 粒度对齐 POS>NEG / 中文文本检索可用。
"""
import json, os, requests, numpy as np
BASE = os.getenv("EMBED_BASE", "http://127.0.0.1:8092")
A = "/root/sw/assets"
BR = ["nike", "starbucks", "cocacola"]
E = lambda b, i: f"{A}/decompose/dec_{b}_e{i}.png"
ok = lambda c: "PASS" if c else "FAIL"
res = {}

r = requests.get(f"{BASE}/readyz", timeout=20).json()
print("readyz:", r["status"], r["ready_towers"], "load_s=", r["load_seconds"])
res["ready"] = r

def emb(path, tower, bbox=None):
    with open(path, "rb") as f:
        data = {"tower": tower}
        if bbox:
            data["bbox"] = ",".join(str(v) for v in bbox)
        rr = requests.post(f"{BASE}/v1/embed", files={"file": (os.path.basename(path), f.read())},
                           data=data, timeout=120)
    rr.raise_for_status()
    return rr.json()["vectors"][tower]

def emb_text(t):
    rr = requests.post(f"{BASE}/v1/embed_text", data={"text": t}, timeout=120)
    rr.raise_for_status()
    return rr.json()["vector"]

# 1 维度 + 归一化契约
v = emb(E("nike", 1), "both")["dino"] if isinstance(emb(E("nike",1),"dino"), dict) else emb(E("nike", 1), "dino")
vd = np.asarray(v, "float32")
c1 = (vd.shape[0] == 1024); c2 = abs(float(np.linalg.norm(vd)) - 1) < 1e-4
print(f"[{ok(c1 and c2)}] 维度/归一化契约 dim={vd.shape[0]} norm={float(np.linalg.norm(vd)):.6f}")
res["dim_norm"] = {"dim": int(vd.shape[0]), "norm": float(np.linalg.norm(vd)), "pass": bool(c1 and c2)}

# 2 同图重复调用幂等（可复现性）
a = np.asarray(emb(E("nike", 1), "dino"), "float32"); b = np.asarray(emb(E("nike", 1), "dino"), "float32")
c3 = float(np.abs(a - b).max()) < 1e-5
print(f"[{ok(c3)}] 同图两次调用逐元素一致 maxdiff={float(np.abs(a-b).max()):.2e}")
res["idempotent"] = {"maxdiff": float(np.abs(a - b).max()), "pass": bool(c3)}

# 3 bbox 裁切生效（裁 logo vs 裁产品应显著不同）
import cv2
im = cv2.imread(f"{A}/posters/poster_nike.png"); H, W = im.shape[:2]
g = lambda l, t, r, b: (int(l * W), int(t * H), int((r - l) * W), int((b - t) * H))
logo = np.asarray(emb(f"{A}/posters/poster_nike.png", "dino", g(0.066, 0.146, 0.226, 0.232)), "float32")
prod = np.asarray(emb(f"{A}/posters/poster_nike.png", "dino", g(0.299, 0.566, 0.936, 0.861)), "float32")
same = np.asarray(emb(E("nike", 1), "dino"), "float32")
s_logo = float(logo @ same); s_prod = float(prod @ same)
c4 = s_logo > s_prod + 0.1
print(f"[{ok(c4)}] 同海报内 bbox 粒度可分：海报裁logo~切图logo={s_logo:.4f}  海报裁产品~切图logo={s_prod:.4f}")
res["bbox_granularity"] = {"logo": s_logo, "product": s_prod, "pass": bool(c4)}

# 4 POS vs NEG 方向（真服务口径复核 UC-07）
negs = []
for ob in BR:
    if ob != "nike":
        negs.append((f"nike_e1~{ob}_e1", float(same @ np.asarray(emb(E(ob, 1), "dino"), "float32"))))
nmax = max(s for _, s in negs)
c5 = s_logo > nmax
print(f"[{ok(c5)}] POS(同元素跨裁法)={s_logo:.4f} > NEG_max(跨品牌)={nmax:.4f}  margin={s_logo-nmax:+.4f}")
res["pos_vs_neg"] = {"pos": s_logo, "neg_max": nmax, "neg": negs, "margin": s_logo - nmax, "pass": bool(c5)}

# 5 中文文本 → 元素检索
lib, names = [], []
for b in BR:
    for i in range(1, 8):
        if os.path.exists(E(b, i)):
            lib.append(np.asarray(emb(E(b, i), "clip"), "float32")); names.append(f"{b}_e{i}")
lib = np.stack(lib)
t2i = []
for q, exp in [("耐克标志", "nike_e1"), ("星巴克 logo", "starbucks_e1"), ("可口可乐 商标", "cocacola_e1"),
               ("红色易拉罐", "cocacola_e4"), ("运动鞋 产品图", "nike_e4")]:
    tv = np.asarray(emb_text(q), "float32"); S = lib @ tv
    top = names[int(np.argmax(S))]
    t2i.append({"query": q, "top1": top, "expect": exp, "hit": top == exp, "score": round(float(S.max()), 4)})
    print(f"[{ok(top == exp)}] 文本「{q}」→ top1={top} (期望 {exp}) score={float(S.max()):.4f}")
res["text2image"] = t2i
res["text2image_hit"] = f"{sum(x['hit'] for x in t2i)}/{len(t2i)}"
print("\ntext→image Top1 命中:", res["text2image_hit"])
json.dump(res, open("/root/sw/uoc_out/embed_service_e2e.json", "w"), ensure_ascii=False, indent=2)
print("[写出] /root/sw/uoc_out/embed_service_e2e.json")
