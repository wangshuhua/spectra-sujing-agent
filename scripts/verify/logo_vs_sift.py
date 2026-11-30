import sys, numpy as np, cv2, torch, torch.nn.functional as F
sys.path.insert(0, "/loftr_src")
from loftr.loftr import LoFTR
from loftr.utils.cvpr_ds_config import default_cfg
dev = "cuda"
ck = torch.load("/wt/loftr_outdoor.ckpt", map_location="cpu", weights_only=False)["state_dict"]
m = LoFTR(default_cfg); m.load_state_dict(ck, strict=False); m.eval().to(dev)

def base_mark(w=640, h=640):
    img = np.full((h, w, 3), 255, np.uint8)
    for cx, col in [(200, (0, 90, 160)), (320, (0, 140, 90)), (440, (40, 60, 200))]:
        pts = []
        for t in np.linspace(0.15, 1.05, 60):
            pts.append([int(cx - 40 + 120 * (t ** 1.7)), int(140 + 360 * t)])
        pts += [[440, 500], [int(cx - 40 + 120 * (1.05 ** 1.7)) - 55, int(500)]]
        cv2.fillPoly(img, [np.array(pts, np.int32)], col)
    return img

def degrade(img, kind):
    h, w = img.shape[:2]
    if kind == "identity":
        return img.copy()
    if kind == "rot8":
        return cv2.warpAffine(img, cv2.getRotationMatrix2D((w / 2, h / 2), 8, 1.0), (w, h), borderValue=(255, 255, 255))
    if kind == "scale0.7":
        s = 0.7
        return cv2.warpAffine(img, np.float32([[s, 0, w * (1 - s) / 2], [0, s, h * (1 - s) / 2]]), (w, h), borderValue=(255, 255, 255))
    if kind == "persp":
        src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
        dst = np.float32([[40, 25], [w - 30, 15], [w - 55, h - 20], [25, h - 40]])
        return cv2.warpPerspective(img, cv2.getPerspectiveTransform(src, dst), (w, h), borderValue=(255, 255, 255))
    if kind == "blur2":
        return cv2.GaussianBlur(img, (0, 0), 2.0)
    if kind == "neg_thicker":
        img2 = np.full((h, w, 3), 255, np.uint8)
        for cx, col in [(200, (0, 90, 160)), (320, (0, 140, 90)), (440, (40, 60, 200))]:
            pts = []
            for t in np.linspace(0.15, 1.05, 60):
                pts.append([int(cx - 70 + 150 * (t ** 1.7)), int(140 + 360 * t)])
            for t in np.linspace(1.05, 0.15, 60):
                pts.append([int(cx - 70 + 150 * (t ** 1.7)) + 70, int(140 + 360 * t)])
            cv2.fillPoly(img2, [np.array(pts, np.int32)], col)
        return img2
    if kind == "neg_2stripes":
        img2 = np.full((h, w, 3), 255, np.uint8)
        for cx, col in [(230, (0, 90, 160)), (410, (0, 140, 90))]:
            pts = []
            for t in np.linspace(0.15, 1.05, 60):
                pts.append([int(cx - 40 + 120 * (t ** 1.7)), int(140 + 360 * t)])
            pts += [[440, 500], [int(cx - 95), 500]]
            cv2.fillPoly(img2, [np.array(pts, np.int32)], col)
        return img2
    if kind == "neg_circle":
        img2 = np.full((h, w, 3), 255, np.uint8)
        cv2.circle(img2, (320, 320), 180, (0, 90, 160), 45)
        cv2.circle(img2, (320, 320), 105, (0, 140, 90), 40)
        cv2.rectangle(img2, (250, 250), (390, 390), (40, 60, 200), 30)
        return img2
    if kind == "neg_text":
        img2 = np.full((h, w, 3), 255, np.uint8)
        cv2.putText(img2, "SUEZ", (95, 350), cv2.FONT_HERSHEY_SIMPLEX, 4.0, (30, 60, 180), 22)
        return img2
    raise ValueError(kind)

def geo(p0, p1):
    if len(p0) < 8:
        return 0, 0.0
    _, mask = cv2.findFundamentalMat(p0.astype(np.float32), p1.astype(np.float32), cv2.FM_RANSAC, 3.0, 0.995)
    if mask is None:
        return 0, 0.0
    ins = int(mask.astype(bool).sum())
    return ins, round(ins / len(p0), 3)

def loftr_pa(a, b):
    ga = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY); gb = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY)
    ta = torch.from_numpy(np.ascontiguousarray(ga)).float()[None, None].to(dev)
    tb = torch.from_numpy(np.ascontiguousarray(gb)).float()[None, None].to(dev)
    with torch.no_grad():
        c0, _ = m.backbone(ta); c1, _ = m.backbone(tb)
        c0 = m.pos_encoding(c0).flatten(2).transpose(1, 2); c1 = m.pos_encoding(c1).flatten(2).transpose(1, 2)
        q0, q1 = m.loftr_coarse(c0, c1)
    sim = (F.normalize(q0, dim=-1) @ F.normalize(q1, dim=-1).transpose(1, 2))[0]
    L, S = sim.shape; Wc = S // (ga.shape[0] // 8)
    i0 = sim.argmax(1); j0 = sim.argmax(0)
    ar = torch.arange(L, device=dev)
    ii = torch.where(j0[i0] == ar)[0]
    hw = ga.shape[0] / 8.0
    p0 = np.stack([(ii % Wc).cpu().numpy(), (ii // Wc).cpu().numpy()], 1).astype(np.float32) * hw
    jj = i0[ii]
    p1 = np.stack([(jj % Wc).cpu().numpy(), (jj // Wc).cpu().numpy()], 1).astype(np.float32) * hw
    ins, r = geo(p0, p1)
    return int(len(ii)), ins, r

def sift_pa(a, b):
    ga = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY); gb = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY)
    s = cv2.SIFT_create(4000)
    # NOTE: kb/db belong to image b (the query), ka/da to image a (the train)
    ka, da = s.detectAndCompute(ga, None)
    kb, db = s.detectAndCompute(gb, None)
    if da is None or db is None or len(ka) < 4 or len(kb) < 4:
        return 0, 0, 0.0
    # This OpenCV wheel has no BFMatcher(trainDescriptors=...) ctor, so pass the
    # train descriptors as knnMatch's second arg: query=db (image b), train=da (image a).
    # DMatch.queryIdx -> index into db; DMatch.trainIdx -> index into da.
    good = []
    for pr in cv2.BFMatcher(cv2.NORM_L2).knnMatch(db, da, k=2):
        if len(pr) == 2 and pr[0].distance < 0.75 * pr[1].distance:
            good.append(pr[0])
    if len(good) < 4:
        return len(good), 0, 0.0
    pa = np.float32([ka[m_.trainIdx].pt for m_ in good]).reshape(-1, 2)
    pb = np.float32([kb[m_.queryIdx].pt for m_ in good]).reshape(-1, 2)
    ins, r = geo(pa, pb)
    return int(len(good)), ins, r

base = base_mark()
POS = ["identity", "rot8", "scale0.7", "persp", "blur2"]
NEG = ["neg_thicker", "neg_2stripes", "neg_circle", "neg_text"]
rows = []
print("%-14s | %-28s | %s" % ("case", "LoFTR(cosine+geom)", "SIFT(knn0.75+geom)"))
for kind in POS + NEG:
    b = degrade(base, kind)
    ln, li, lr = loftr_pa(base, b)
    sn, si, sr = sift_pa(base, b)
    grp = "POS" if kind in POS else "NEG"
    rows.append({"case": kind, "group": grp, "loftr": [ln, li, lr], "sift": [sn, si, sr]})
    print("%-14s | n=%-5d inl=%-5d r=%.3f | n=%-5d inl=%-5d r=%.3f  [%s]" % (kind, ln, li, lr, sn, si, sr, grp))

def sep(key):
    p = [r[key][1] for r in rows if r["group"] == "POS"]
    n = [r[key][1] for r in rows if r["group"] == "NEG"]
    return min(p), max(n), min(p) > max(n)
for key, name in (("loftr", "LoFTR"), ("sift", "SIFT")):
    lo, hi, ok = sep(key)
    print("%-6s separable by geo_inliers: min(POS)=%d max(NEG)=%d -> %s" % (name, lo, hi, "YES" if ok else "NO"))
    print("       leaked negatives:", [r["case"] for r in rows if r["group"] == "NEG" and r[key][1] >= min([x[key][1] for x in rows if x["group"] == "POS"])])
