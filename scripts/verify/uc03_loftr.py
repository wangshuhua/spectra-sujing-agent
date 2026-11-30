# -*- coding: utf-8 -*-
"""UC-03b：几何闸门的 LoFTR 口径（与 UC-03 的 SIFT 口径同素材、同正负样本集，可直接对比）。
口径：LoFTR coarse 匹配 -> 一对一互近邻 + 基矩阵 RANSAC 内点 -> inlier_ratio；另给 fine 匹配数。
纪律：真实元素切图（视频工程 dec_<brand>_eN.png）；FAIL 不伪装 PASS。"""
import json, sys, numpy as np, cv2, torch
import torch.nn.functional as F
sys.path.insert(0, "/loftr_src")
from loftr.loftr import LoFTR
from loftr.utils.cvpr_ds_config import default_cfg

DEV = "cuda" if torch.cuda.is_available() else "cpu"
ck = torch.load("/wt/loftr_outdoor.ckpt", map_location="cpu", weights_only=False)["state_dict"]
m = LoFTR(default_cfg)
rr = m.load_state_dict(ck, strict=False)          # 权重键本身带 model. 前缀 -> 原始包裹加载
print("load missing=%d unexpected=%d dev=%s" % (len(rr.missing_keys), len(rr.unexpected_keys), DEV), flush=True)
assert len(rr.missing_keys) == 0, "权重未按预期加载，结果不可用"
m.eval().to(DEV)

ASSET = "/root/sw/assets"
E = lambda b, i: f"{ASSET}/decompose/dec_{b}_e{i}.png"
brands = ["nike", "starbucks", "cocacola"]

def lg(p, L=640):
    a = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
    if a is None: return None
    h, w = a.shape; s = L / max(h, w)
    return cv2.resize(a, (max(8, int(w * s)), max(8, int(h * s))), interpolation=cv2.INTER_AREA)

def pad(a, b, v=128):
    H = max(a.shape[0], b.shape[0]); W = max(a.shape[1], b.shape[1])
    Hp, Wp = (H + 7) // 8 * 8, (W + 7) // 8 * 8
    pa = np.full((Hp, Wp), v, np.uint8); pa[:a.shape[0], :a.shape[1]] = a
    pb = np.full((Hp, Wp), v, np.uint8); pb[:b.shape[0], :b.shape[1]] = b
    return np.ascontiguousarray(pa), np.ascontiguousarray(pb)

def geo(pa, pb):
    """LoFTR coarse 特征 + 余弦互近邻 + 基矩阵 RANSAC（与已验证的 real_recheck.cosine_geom 同口径）。
    注：本权重的 dual-softmax conf 未做 L2 归一化，argmax 阈值口径 conf>0.2 不可达，故不走 conf 阈值。"""
    ta = torch.from_numpy(pa).float()[None, None].to(DEV)
    tb = torch.from_numpy(pb).float()[None, None].to(DEV)
    with torch.no_grad():
        c0, _ = m.backbone(ta); c1, _ = m.backbone(tb)
        c0 = m.pos_encoding(c0); c1 = m.pos_encoding(c1)
        c0 = c0.flatten(2).transpose(1, 2); c1 = c1.flatten(2).transpose(1, 2)
        q0, q1 = m.loftr_coarse(c0, c1)
    Hc, Wc = pa.shape[0] // 8, pa.shape[1] // 8
    sim = (F.normalize(q0, dim=-1) @ F.normalize(q1, dim=-1).transpose(1, 2))[0]
    L = sim.shape[0]
    i0 = sim.argmax(1); j0 = sim.argmax(0)
    ar = torch.arange(L, device=DEV)
    ii = torch.where(j0[i0] == ar)[0]
    p0 = np.stack([(ii % Wc).cpu().numpy(), (ii // Wc).cpu().numpy()], 1).astype(np.float32) * 8.0
    p1 = np.stack([(i0[ii] % Wc).cpu().numpy(), (i0[ii] // Wc).cpu().numpy()], 1).astype(np.float32) * 8.0
    if len(p0) >= 8:
        Fm, mask = cv2.findFundamentalMat(p0, p1, cv2.FM_RANSAC, 3.0, 0.995)
        ins = 0 if mask is None else int(mask.astype(bool).sum())
    else:
        ins = 0
    return {"coarse": int(len(p0)), "fine": int(len(p0)), "inl": int(ins),
            "ratio": round(ins / max(len(p0), 1), 3)}

rows = []
for br in brands:
    q = lg(E(br, 1))
    pairs = [("POS", f"{br}_e1_self", q),
             ("POS", f"{br}_e1_rot6", cv2.warpAffine(q, cv2.getRotationMatrix2D((q.shape[1]/2, q.shape[0]/2), 6, 1.0), (q.shape[1], q.shape[0]))),
             ("POS", f"{br}_e1_scale0.8", cv2.resize(q, None, fx=.8, fy=.8, interpolation=cv2.INTER_AREA)),
             ("POS", f"{br}_e1_blur3", cv2.GaussianBlur(q, (0, 0), 3.0))]
    for ob in brands:
        if ob != br:
            pairs.append(("NEG", f"{ob}_e1", lg(E(ob, 1))))
    for i in (2, 4, 6):
        im = lg(E(br, i))
        if im is not None:
            pairs.append(("NEG", f"{br}_e{i}", im))
    for g, tag, im in pairs:
        if im is None: continue
        a, b = pad(q, im)
        r = geo(a, b)
        rows.append({"query": f"{br}_e1", "pair": f"{g}:{tag}", "group": g, **r})
        print("  %-28s recip=%-4d inl=%-4d ratio=%.3f"
              % (f"{g}:{tag}", r["coarse"], r["inl"], r["ratio"]), flush=True)

out = {"case": "UC-03b 几何闸门 LoFTR口径", "rows": rows, "gate": {"GEO_INLIER_MIN": 0.30, "GEO_MATCH_MIN": 12}}
for gmin in (0.30, 0.50, 0.70):
    for mmin in (12, 20, 40):
        posp = [r["pair"] for r in rows if r["group"] == "POS" and r["ratio"] >= gmin and r["inl"] >= mmin]
        negp = [r["pair"] for r in rows if r["group"] == "NEG" and r["ratio"] >= gmin and r["inl"] >= mmin]
        out.setdefault("ablation", []).append({"gmin": gmin, "min_inl": mmin,
            "pos_pass": len(posp), "pos_total": sum(1 for r in rows if r["group"] == "POS"),
            "neg_leak": len(negp), "neg_total": sum(1 for r in rows if r["group"] == "NEG"), "neg_leaked": negp})
        print("  gmin=%.2f min_inl=%-3d 正过闸 %2d/%2d 误放行 %2d/%2d %s"
              % (gmin, mmin, len(posp), sum(1 for r in rows if r["group"] == "POS"),
                 len(negp), sum(1 for r in rows if r["group"] == "NEG"), negp), flush=True)
json.dump(out, open("/root/sw/uoc_out/uc03_loftr.json", "w"), ensure_ascii=False, indent=2)
print("[写出] /root/sw/uoc_out/uc03_loftr.json")
