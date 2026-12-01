# -*- coding: utf-8 -*-
"""验证**业务侧客户端**（core.models.registry → HttpEmbedder）打通真实 spectra-embed。
不是直连 HTTP，而是走 app/embed 实际使用的那条代码路径。"""
import os, sys, json
os.environ["EMBED_BASE"] = "http://127.0.0.1:8092"
os.environ["EMBED_USE_REAL"] = "true"
sys.path.insert(0, "/root/sw/probe")
import numpy as np
from core.models.registry import get_embedder_dino, get_embedder_clip, registry_snapshot
from core.models.http_embed import HttpEmbedder, EmbedServiceError

A = "/root/sw/assets"
BR = ["nike", "starbucks", "cocacola"]
E = lambda b, i: f"{A}/decompose/dec_{b}_e{i}.png"
ok = lambda c: "PASS" if c else "FAIL"
out = {}

d, c = get_embedder_dino(), get_embedder_clip()
print("registry 返回的实现:", type(d).__name__, d.name, "/", type(c).__name__, c.name)
assert isinstance(d, HttpEmbedder) and isinstance(c, HttpEmbedder), "未切到真实实现！"
snap = {r["registry_key"]: (r["is_real"], r["is_stub"]) for r in registry_snapshot()}
print("model_ver 上报:", {k: snap[k] for k in ("embed_dino", "embed_clip", "embed_text", "matcher")})
out["registry"] = {k: list(snap[k]) for k in ("embed_dino", "embed_clip", "embed_text", "matcher")}
out["backend"] = {"dino": type(d).__name__, "clip": type(c).__name__}

# 1 ready 探针
r = d.ready(); print(f"[{ok(r['ok'])}] ready() -> {r.get('status')} towers={r.get('ready_towers')}")
out["ready"] = r

# 2 embed_image：维度 + 归一化
v = np.asarray(d.embed_image(E("nike", 1)), "float32")
c1 = v.shape[0] == 1024 and abs(float(np.linalg.norm(v)) - 1) < 1e-4
print(f"[{ok(c1)}] embed_image dim={v.shape[0]} norm={float(np.linalg.norm(v)):.6f}")
out["embed_image"] = {"dim": int(v.shape[0]), "norm": float(np.linalg.norm(v)), "pass": bool(c1)}

# 3 bbox 走客户端参数（(x,y,w,h) 语义与 decompose 一致）
import cv2
im = cv2.imread(f"{A}/posters/poster_nike.png"); H, W = im.shape[:2]
g = lambda l, t, r_, b_: (int(l * W), int(t * H), int((r_ - l) * W), int((b_ - t) * H))
logo = np.asarray(d.embed_image(f"{A}/posters/poster_nike.png", g(0.066, 0.146, 0.226, 0.232)), "float32")
prod = np.asarray(d.embed_image(f"{A}/posters/poster_nike.png", g(0.299, 0.566, 0.936, 0.861)), "float32")
same = np.asarray(d.embed_image(E("nike", 1)), "float32")
s_logo, s_prod = float(logo @ same), float(prod @ same)
c2 = s_logo > s_prod + 0.1
print(f"[{ok(c2)}] bbox 粒度经客户端可分：裁logo={s_logo:.4f} vs 裁产品={s_prod:.4f}")
out["bbox"] = {"logo_vs_crop": s_logo, "product_vs_crop": s_prod, "pass": bool(c2)}

# 4 embed_text（CLIP 文本塔）
tv = np.asarray(c.embed_text("耐克标志"), "float32")
lib = np.stack([np.asarray(c.embed_image(E(b, i)), "float32")
                for b in BR for i in range(1, 8) if os.path.exists(E(b, i))])
names = [f"{b}_e{i}" for b in BR for i in range(1, 8) if os.path.exists(E(b, i))]
top = names[int(np.argmax(lib @ tv))]
c3 = top == "nike_e1"
print(f"[{ok(c3)}] embed_text(「耐克标志」)→ top1={top}  norm={float(np.linalg.norm(tv)):.6f}")
out["embed_text"] = {"top1": top, "pass": bool(c3)}

# 5 DINOv2 无文本塔：必须显式失败，不能静默返回伪向量
try:
    d.embed_text("x"); print("[FAIL] DINO 文本塔未拦截"); out["dino_text_guard"] = False
except NotImplementedError:
    print("[PASS] DINO 无文本塔 → 显式 NotImplementedError"); out["dino_text_guard"] = True

# 6 服务挂掉时必须报错，绝不回落伪向量（这是筛查定级可信的前提）
bad = HttpEmbedder(base="http://127.0.0.1:1", tower="dino")
try:
    bad.embed_image(E("nike", 1)); print("[FAIL] 服务不可用却静默通过"); out["fail_loud"] = False
except EmbedServiceError as e:
    print("[PASS] 服务不可用 → 显式报错:", str(e)[:70]); out["fail_loud"] = True

alls = [v2 for k, v2 in out.items() if isinstance(v2, bool)] + \
       [out["embed_image"]["pass"], out["bbox"]["pass"], out["embed_text"]["pass"]]
print("\n客户端到真实服务全链路:", "PASS" if all(alls) else "FAIL")
json.dump(out, open("/root/sw/uoc_out/client_e2e.json", "w"), ensure_ascii=False, indent=2)
print("[写出] /root/sw/uoc_out/client_e2e.json")
