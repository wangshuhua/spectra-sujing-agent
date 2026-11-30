import sys, numpy as np, cv2, torch, torch.nn.functional as F
sys.path.insert(0, "/loftr_src")
from loftr.loftr import LoFTR
from loftr.utils.cvpr_ds_config import default_cfg
dev = "cuda"
ck = torch.load("/wt/loftr_outdoor.ckpt", map_location="cpu", weights_only=False)["state_dict"]
m = LoFTR(default_cfg); m.load_state_dict(ck, strict=False); m.eval().to(dev)
LB = "/root/assets/phototourism_sample_images/"

def lg(p, L=640):
    a = cv2.imread(p, cv2.IMREAD_GRAYSCALE); h, w = a.shape; s = L / max(h, w)
    return cv2.resize(a, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)

def full_forward(a, b, tag, thr=0.2):
    d = {"image0": torch.from_numpy(np.ascontiguousarray(a)).float()[None, None].to(dev),
         "image1": torch.from_numpy(np.ascontiguousarray(b)).float()[None, None].to(dev)}
    with torch.no_grad():
        m(d)
    print("%-34s FULL_FORWARD coarse=%-5d fine=%-5d" % (tag, len(d["mkpts0_c"]), len(d["mkpts0_f"])))
    return d

def cosine_geom(pa, pb, tag):
    ta = torch.from_numpy(np.ascontiguousarray(pa)).float()[None, None].to(dev)
    tb = torch.from_numpy(np.ascontiguousarray(pb)).float()[None, None].to(dev)
    with torch.no_grad():
        c0, _ = m.backbone(ta); c1, _ = m.backbone(tb)
        c0 = m.pos_encoding(c0); c1 = m.pos_encoding(c1)
        c0 = c0.flatten(2).transpose(1, 2); c1 = c1.flatten(2).transpose(1, 2)
        q0, q1 = m.loftr_coarse(c0, c1)
    Hc, Wc = pa.shape[0] // 8, pa.shape[1] // 8
    sim = (F.normalize(q0, dim=-1) @ F.normalize(q1, dim=-1).transpose(1, 2))[0]
    L = sim.shape[0]
    i0 = sim.argmax(1); j0 = sim.argmax(0)
    ar = torch.arange(L, device=dev)
    ii = torch.where(j0[i0] == ar)[0]
    hw = 8.0
    p0 = np.stack([(ii % Wc).cpu().numpy(), (ii // Wc).cpu().numpy()], 1).astype(np.float32) * hw
    jj = i0[ii]
    p1 = np.stack([(jj % Wc).cpu().numpy(), (jj // Wc).cpu().numpy()], 1).astype(np.float32) * hw
    if len(p0) >= 8:
        _, mask = cv2.findFundamentalMat(p0, p1, cv2.FM_RANSAC, 3.0, 0.995)
        ins = 0 if mask is None else int(mask.astype(bool).sum())
    else:
        ins = 0
    print("%-34s COSINE_GEOM recip=%-5d geo_inl=%-5d ratio=%.3f" % (tag, len(p0), ins, ins / max(len(p0), 1)))
    return ins

def pad(a, b, v=128):
    H = max(a.shape[0], b.shape[0]); W = max(a.shape[1], b.shape[1])
    Hp, Wp = (H + 7) // 8 * 8, (W + 7) // 8 * 8
    pa = np.full((Hp, Wp), v, np.uint8); pa[:a.shape[0], :a.shape[1]] = a
    pb = np.full((Hp, Wp), v, np.uint8); pb[:b.shape[0], :b.shape[1]] = b
    return pa, pb

A = lg(LB + "london_bridge_49190386_5209386933.jpg")
B = lg(LB + "london_bridge_19481797_2295892421.jpg")
C = lg(LB + "piazza_san_marco_58751010_4849458397.jpg")
pa, pb = pad(A, B)
pc = cv2.resize(C, (pa.shape[1], pa.shape[0]))
pc, _ = pad(pc, pa)
full_forward(pa, pb, "london bridge pair")
cosine_geom(pa, pb, "london bridge pair")
cosine_geom(pa, pa.copy(), "self identity (control)")
cosine_geom(pa, pc, "cross-scene negative")
