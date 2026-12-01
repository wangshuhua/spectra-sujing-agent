# -*- coding: utf-8 -*-
"""UC-07 v2 修正版：双塔真值判别（粒度对齐 + 真实检索口径）
A) POS(同粒度): 海报按 GT 框裁出元素 i  vs  同海报分解出的 e{i} 切图 -> 应最高
B) NEG: 同海报不同角色 e1 vs e{j}、跨品牌同角色 e1 vs e1
C) 真实检索: 以 X_e1 为 query 在 21 个元素切图库中排序, 看 X_e1 是否 Top-1 / 名次分布
判据：C 的 Top-1 命中率 + A/B 的 margin。产出阈值建议。
"""
import json, os, sys, numpy as np, cv2, torch
from PIL import Image
import cn_clip.clip as C
sys.path.insert(0, "/root/sw/tests")
from gt_spec import SPEC

ASSET = "/root/sw/assets"
dev = "cuda"
brands = ["nike", "starbucks", "cocacola"]
E = lambda b, i: f"{ASSET}/decompose/dec_{b}_e{i}.png"

from transformers import AutoModel
dm = AutoModel.from_pretrained("/root/sw/weights_hub/dinov2-large", torch_dtype=torch.float32).eval().to(dev)
_MEAN = torch.tensor([0.485, 0.456, 0.406])[:, None, None]
_STD  = torch.tensor([0.229, 0.224, 0.225])[:, None, None]

def dino_bgr(img, size=518):
    rgb = cv2.cvtColor(img, cv2.COLOR_BGRA2RGB) if (img.ndim == 3 and img.shape[2] == 4) else cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    x = torch.from_numpy(cv2.resize(rgb, (size, size))).permute(2, 0, 1).float().div_(255.0)
    x = (x - _MEAN) / _STD
    with torch.no_grad():
        f = dm(pixel_values=x[None].to(dev)).last_hidden_state[:, 0]
    return torch.nn.functional.normalize(f, dim=-1)[0].cpu().numpy()

cmodel, _tf = C.load_from_name("ViT-H-14", device=dev, download_root="/weights_dl")
cmodel.eval()

def clip_bgr(img):
    if img.ndim == 3 and img.shape[2] == 4:
        rgb = cv2.cvtColor(img, cv2.COLOR_BGRA2RGB)
    else:
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    x = _tf(Image.fromarray(rgb))[None].to(dev)
    with torch.no_grad():
        f = cmodel.encode_image(x)
    return (f / f.norm(dim=-1, keepdim=True))[0].cpu().numpy()

def load_any(p):
    return cv2.imread(p, cv2.IMREAD_UNCHANGED)

cache_d, cache_c = {}, {}
def vec(p, loader):
    key = id(loader)
    c = cache_d if loader is dino_bgr else cache_c
    if p not in c:
        c[p] = loader(load_any(p))
    return c[p]

def crop_poster(brand, idx):
    """按 GT 归一化框从海报裁元素；e5 背景取交集安全区避免整图"""
    poster = cv2.imread(f"{ASSET}/posters/poster_{brand}.png")
    H, W = poster.shape[:2]
    name, desc, box, role, src = SPEC[brand]["elements"][idx - 1]
    l, t, r, b = box
    if role == "background":
        l, t = max(l, 0.30), max(t, 0.30)
        r, b = min(r, 0.70), min(b, 0.62)
    x0, y0, x1, y1 = int(l * W), int(t * H), int(r * W), int(b * H)
    x1, y1 = max(x1, x0 + 32), max(y1, y0 + 32)
    return poster[y0:y1, x0:x1]

# ---------- A/B 配对 ----------
rows = []
for b in brands:
    q = E(b, 1)
    vd, vc = vec(q, dino_bgr), vec(q, clip_bgr)
    # POS 同粒度：海报 GT 裁 e1 vs 切图 e1
    pc_d = float(vd @ dino_bgr(crop_poster(b, 1)))
    pc_c = float(vc @ clip_bgr(crop_poster(b, 1)))
    rows.append({"pair": f"{b}_e1 ~ poster[{b}]_crop_e1", "group": "POS_crop_same", "dino": round(pc_d, 4), "clip": round(pc_c, 4)})
    # NEG 同素材跨角色
    for j in range(2, 8):
        p = E(b, j)
        if not os.path.exists(p):
            continue
        rows.append({"pair": f"{b}_e1 ~ {b}_e{j}", "group": "NEG_crossrole",
                     "dino": round(float(vd @ vec(p, dino_bgr)), 4),
                     "clip": round(float(vc @ vec(p, clip_bgr)), 4)})
    # NEG 跨品牌同角色
    for ob in brands:
        if ob == b:
            continue
        p = E(ob, 1)
        rows.append({"pair": f"{b}_e1 ~ {ob}_e1", "group": "NEG_crossbrand",
                     "dino": round(float(vd @ vec(p, dino_bgr)), 4),
                     "clip": round(float(vc @ vec(p, clip_bgr)), 4)})

# ---------- C 真实检索 ----------
lib = [(f"{b}_e{i}", E(b, i)) for b in brands for i in range(1, 8) if os.path.exists(E(b, i))]
lib_d = np.stack([vec(p, dino_bgr) for _, p in lib]); lib_c = np.stack([vec(p, clip_bgr) for _, p in lib])
names = [n for n, _ in lib]
retr = []
for b in brands:
    q = f"{b}_e1"
    qd, qc = vec(E(b, 1), dino_bgr), vec(E(b, 1), clip_bgr)
    for tag, S in (("dino", lib_d @ qd), ("clip", lib_c @ qc), ("fused", 0.5 * (lib_d @ qd) + 0.5 * (lib_c @ qc))):
        order = np.argsort(-S)
        rank = int(np.where([names[i] == q for i in order])[0][0]) + 1
        top = [(names[i], round(float(S[i]), 4)) for i in order[:5]]
        retr.append({"query": q, "tower": tag, "rank_self": rank, "top5": top})
        rows.append({"pair": f"RETR[{q}/{tag}] rank={rank}", "group": "RETR", "dino": round(float(S[order[0]]), 4), "clip": rank})

for r in rows:
    if r["group"] != "RETR":
        print("%-34s %-15s dino=%.4f clip=%.4f" % (r["pair"], r["group"], r["dino"], r["clip"]), flush=True)
print("\n=== 检索(自查询 Top-K, 库=21元素切图) ===")
for r in retr:
    print("%-14s %-6s rank_self=%d  top1=%s" % (r["query"], r["tower"], r["rank_self"], r["top5"][0]))

def stat(g):
    d = [r["dino"] for r in rows if r["group"] == g]; c = [r["clip"] for r in rows if r["group"] == g]
    return {"n": len(d), "dino_min": min(d), "dino_max": max(d), "dino_mean": round(float(np.mean(d)), 4),
            "clip_min": min(c), "clip_max": max(c), "clip_mean": round(float(np.mean(c)), 4)} if d else {}

groups = sorted({r["group"] for r in rows if r["group"] != "RETR"})
summary = {g: stat(g) for g in groups}
margin = {}
for tower in ("dino", "clip"):
    pos = [r[tower] for r in rows if r["group"] == "POS_crop_same"]
    neg = [r[tower] for r in rows if r["group"].startswith("NEG")]
    margin[tower] = {"POS_min": min(pos), "NEG_max": max(neg), "margin": round(min(pos) - max(neg), 4)}
print("\n" + json.dumps({"summary": summary, "margin": margin}, ensure_ascii=False, indent=2))
top1 = sum(1 for r in retr if r["rank_self"] == 1)
json.dump({"rows": rows, "summary": summary, "margin": margin, "retrieval": retr,
           "top1_rate": {"dino": sum(1 for r in retr if r["tower"] == "dino" and r["rank_self"] == 1) / max(1, len(brands)),
                         "clip": sum(1 for r in retr if r["tower"] == "clip" and r["rank_self"] == 1) / max(1, len(brands)),
                         "fused": sum(1 for r in retr if r["tower"] == "fused" and r["rank_self"] == 1) / max(1, len(brands))}},
          open("/root/sw/uoc_out/embed_discrim2.json", "w"), ensure_ascii=False, indent=2)
print("\n[写出] /root/sw/uoc_out/embed_discrim2.json")
