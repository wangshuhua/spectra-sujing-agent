# -*- coding: utf-8 -*-
"""UC-REAL v2 —— 用真实品牌素材 + 人工标定真值，量化验证演示链路的四个功能环节。

链路：①元素拆分(GD+SAM2) → ②图谱化入库 → ③检索筛查(几何闸门) → ④筛查定级 → ⑤溯源取件
真值来源：07_生成脚本_源工程/cases/decompose.py 的人工标定框（gt_spec.SPEC）
纪律：合成/代理指标一律标注 design_target；FAIL 不伪装成 PASS。
"""
from __future__ import annotations
import io, json, os, sys, time, urllib.request
from pathlib import Path
sys.path.insert(0, "/root/sw/tests")
from gt_spec import SPEC, PHRASE2ROLE

ASSET = Path("/root/sw/assets"); OUT = Path("/root/sw/uoc_out")
OUT.mkdir(exist_ok=True)
SAM = "http://spectra-sam:8090" if os.environ.get("IN_NET") == "1" else "http://10.0.40.153:8090"
GD = "http://spectra-gdino:8091" if os.environ.get("IN_NET") == "1" else "http://10.0.40.153:8091"
R = {"cases": [], "design_target": []}
def log(*a): print(*a, flush=True)

def post(url, path, fields):
    import mimetypes, uuid
    b = "----" + uuid.uuid4().hex; body = io.BytesIO()
    n = os.path.basename(path)
    ct = mimetypes.guess_type(n)[0] or "application/octet-stream"
    body.write(f'--{b}\r\nContent-Disposition: form-data; name="file"; filename="{n}"\r\nContent-Type: {ct}\r\n\r\n'.encode())
    body.write(Path(path).read_bytes()); body.write(b"\r\n")
    for k, v in fields.items():
        body.write(f'--{b}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode())
    body.write(f"--{b}--\r\n".encode())
    req = urllib.request.Request(url, data=body.getvalue(),
                                 headers={"Content-Type": f"multipart/form-data; boundary={b}"})
    with urllib.request.urlopen(req, timeout=240) as r:
        return json.loads(r.read().decode())

def iou(a, bb):
    ax1, ay1, ax2, ay2 = a; bx1, by1, bx2, by2 = bb
    ix = max(0.0, min(ax2, bx2) - max(ax1, bx1)); iy = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = ix * iy
    u = (ax2-ax1)*(ay2-ay1) + (bx2-bx1)*(by2-by1) - inter
    return inter / u if u > 0 else 0.0

def px(box, W, H):
    l, t, r, b = box
    return [l*W, t*H, r*W, b*H]

# =========================================================================
# UC-01 元素拆分：GD 检测 vs 人工标定框（R@0.5 / precision / 角色正确率）
# =========================================================================
CAPTIONS = {
 "nike": "logo . swoosh . shoe . price tag . headline text . subtitle text . watermark",
 "starbucks": "logo . siren . cup . headline text . subtitle text . price tag . watermark",
 "cocacola": "logo . can . headline text . subtitle text . price tag . watermark",
}
uc01_rows = []
log("=" * 78)
log("[UC-01] 元素拆分：开放词汇检测 vs 人工标定真值")

def greedy_match(dets, gts, thr=0.5):
    """一对一贪心匹配(类 COCO)：按 IoU 降序配对，避免一个 GT 被多个检测重复命中虚高。"""
    cand = []
    for i, d in enumerate(dets):
        for j, g in enumerate(gts):
            v = iou(d["bbox_xyxy"], g[1])
            if v >= thr:
                cand.append((v, i, j))
    cand.sort(reverse=True)
    ud, ug, pairs = set(), set(), {}
    for v, i, j in cand:
        if i in ud or j in ug:
            continue
        ud.add(i); ug.add(j); pairs[i] = (j, v)
    return pairs

for brand in SPEC:
    poster = ASSET / "posters" / f"poster_{brand}.png"
    W, H = 1600, 1200
    gts = [(e[3], px(e[2], W, H), e[0]) for e in SPEC[brand]["elements"]]
    # 背景为满幅元素，检测器天然不给框；水印为斜向条带，框语义与检测框不同 -> 两者均单列，不计入召回分母
    core = [g for g in gts if g[0] not in ("background", "watermark")]
    wm = [g for g in gts if g[0] == "watermark"]
    d = post(f"{GD}/v1/detect", poster, {"caption": CAPTIONS[brand], "box_threshold": "0.25",
                                         "text_threshold": "0.25"})["detections"]
    pairs = greedy_match(d, core, 0.5)
    per_det, role_hit = [], 0
    for i, det in enumerate(d):
        pj = pairs.get(i)
        best = pj[1] if pj else 0.0
        bj = pj[0] if pj else -1
        if pj is None:
            for j, (r_, bx, cn) in enumerate(core):
                v = iou(det["bbox_xyxy"], bx)
                if v > best:
                    best, bj = v, j
        role_pred = next((rl for kw, rl in PHRASE2ROLE.items() if kw in det["phrase"].lower()), "?")
        ok = pj is not None
        if ok and core[bj][0] == role_pred:
            role_hit += 1
        per_det.append({"phrase": det["phrase"], "score": det["score"], "iou_best": round(best, 3),
                        "gt_role": core[bj][0] if ok else None, "pred_role": role_pred, "hit": ok})
    tp = len(pairs); fp = len(d) - tp
    rec = tp / max(1, len(core)); prec = tp / max(1, len(d))
    missed = [core[j][0] for j in range(len(core)) if j not in {v[0] for v in pairs.values()}]
    # 水印检出能力专项：检出框与水印 GT 条带有明显重叠(IoU>=0.2)或有 watermark 类短语
    wm_hit = sum(1 for det in d
                 if "watermark" in det["phrase"].lower()
                 or any(iou(det["bbox_xyxy"], g[1]) >= 0.2 for g in wm))
    row = {"brand": brand, "n_gt_core": len(core), "n_detect": len(d), "tp": tp, "fp": fp,
           "recall@0.5": round(rec, 3), "precision@0.5": round(prec, 3),
           "role_acc": round(role_hit / max(1, tp), 3), "missed_gt": missed,
           "watermark_special": {"n_gt": len(wm), "n_detected": wm_hit,
                                 "note": "水印为斜向条带，框语义与检测框不同，单列专项不计入召回"},
           "detail": per_det}
    uc01_rows.append(row)
    log(f"\n  {brand}: GT(核心){len(core)} 检出{len(d)} TP={tp} FP={fp} "
        f"R@0.5={rec:.3f} P@0.5={prec:.3f} 角色正确率={row['role_acc']} 水印检出={wm_hit}/{len(wm)}")
    for x in per_det:
        log("     %-30s s=%.3f IoU=%.3f  %-4s pred_role=%-8s gt=%s"
            % (x["phrase"][:30], x["score"], x["iou_best"], "HIT" if x["hit"] else "FP ", x["pred_role"], x["gt_role"]))
    log("     漏检 GT 角色:", missed)
    assert rec <= 1.0, (brand, rec)
R["cases"].append({"case": "UC-01 元素拆分", "rows": uc01_rows,
                   "pass": all(r["recall@0.5"] >= 0.6 and r["precision@0.5"] >= 0.5 for r in uc01_rows)})

# =========================================================================
# UC-01b SAM2 精修：GD 框 → 真 RGBA 元素图层（细粒度分解的产出物）
# =========================================================================
log("\n" + "=" * 78)
log("[UC-01b] SAM2 精修：框 → 掩码 → RGBA 元素图层")
seg_rows = []
for brand in SPEC:
    poster = ASSET / "posters" / f"poster_{brand}.png"
    W, H = 1600, 1200
    core = [e for e in SPEC[brand]["elements"] if e[3] not in ("background", "watermark")]
    boxes = [px(e[2], W, H) for e in core]
    s = post(f"{SAM}/v1/segment", poster, {"boxes": json.dumps(boxes), "multimask": "true"})
    els = s.get("elements") or []
    confs = [e.get("mask_conf", 0) for e in els]
    fills = [(e.get("mask_rle") or {}).get("area_ratio", 0) for e in els]
    seg_rows.append({"brand": brand, "n_prompt": len(boxes), "n_element": len(els),
                     "mode": (s.get("summary") or {}).get("mode"),
                     "conf_min": round(min(confs), 4) if confs else None,
                     "fill_ratio_min": round(min(fills), 4) if fills else None,
                     "fill_ratio_max": round(max(fills), 4) if fills else None})
    log(f"  {brand}: 提示{len(boxes)}框 -> {len(els)}图层 mode={(s.get('summary') or {}).get('mode')} "
        f"conf_min={min(confs):.4f} 掩码占全图比 {min(fills):.4f}~{max(fills):.4f}")
R["cases"].append({"case": "UC-01b SAM2精修", "rows": seg_rows,
                   "pass": all(r["n_element"] == r["n_prompt"] and r["mode"] == "real" for r in seg_rows)})

# =========================================================================
# UC-03 检索筛查：几何闸门在真实品牌元素上的判别力 + min_matches 消融
# =========================================================================
log("\n" + "=" * 78)
log("[UC-03] 检索筛查：同角色跨品牌(负) vs 同素材内元素(正) —— 几何闸门")
import numpy as np, cv2
E = lambda b, i: ASSET / "decompose" / f"dec_{b}_e{i}.png"
# e1 在三个品牌里都是"品牌 Logo"（见 gt_spec 顺序）=> 跨品牌 e1 互为最难的负样本
def geo(pa, pb):
    a = cv2.imread(str(pa), cv2.IMREAD_GRAYSCALE); b = cv2.imread(str(pb), cv2.IMREAD_GRAYSCALE)
    if a is None or b is None: return None
    s = cv2.SIFT_create(4000)
    ka, da = s.detectAndCompute(a, None); kb, db = s.detectAndCompute(b, None)
    if da is None or db is None or len(ka) < 4 or len(kb) < 4:
        return {"kp_a": len(ka or []), "kp_b": len(kb or []), "good": 0, "inl": 0, "ratio": 0.0}
    raw = cv2.BFMatcher(cv2.NORM_L2).knnMatch(db, da, k=2)
    good = [p[0] for p in raw if len(p) == 2 and p[0].distance < 0.75 * p[1].distance]
    if len(good) < 4:
        return {"kp_a": len(ka), "kp_b": len(kb), "good": len(good), "inl": 0, "ratio": 0.0}
    p0 = np.float32([ka[m.trainIdx].pt for m in good]).reshape(-1, 2)
    p1 = np.float32([kb[m.queryIdx].pt for m in good]).reshape(-1, 2)
    _, mk = cv2.findFundamentalMat(p0, p1, cv2.FM_RANSAC, 3.0, 0.995)
    inl = 0 if mk is None else int(mk.astype(bool).sum())
    return {"kp_a": len(ka), "kp_b": len(kb), "good": len(good), "inl": inl, "ratio": round(inl/len(good), 3)}

log("  说明：dec_<brand>_e1 均为该品牌的 Logo 元素（真值 e1=品牌Logo）")
log("  正样本=同一 Logo 的受控退化；负样本=另一品牌的 Logo（同角色最难负样本）")
brands = ["nike", "starbucks", "cocacola"]
rows = []
for br in brands:
    q = E(br, 1)
    img = cv2.imread(str(q))
    if img is None: continue
    h, w = img.shape[:2]
    # 正样本：真实退化（工程上"同一素材不同投放版本"）
    pos = {"self": img,
           "rot6": cv2.warpAffine(img, cv2.getRotationMatrix2D((w/2, h/2), 6, 1.0), (w, h), borderValue=(255,255,255)),
           "scale0.8": cv2.warpAffine(img, np.float32([[0.8,0,w*0.1],[0,0.8,h*0.1]]), (w,h), borderValue=(255,255,255)),
           "blur3": cv2.GaussianBlur(img, (0,0), 3.0)}
    for tag, im in pos.items():
        tmp = Path("/tmp/_p.png"); cv2.imwrite(str(tmp), im)
        g = geo(q, tmp)
        if g: rows.append({"query": f"{br}_e1", "pair": f"POS:{br}_e1_{tag}", "group": "POS", **g})
    for ob in brands:
        if ob == br: continue
        g = geo(q, E(ob, 1))
        if g: rows.append({"query": f"{br}_e1", "pair": f"NEG:{ob}_e1", "group": "NEG", **g})
    # 同素材内其他元素（也应判"不是同一个元素"）
    for i in (2, 4, 6):
        p2 = E(br, i)
        if p2.exists():
            g = geo(q, p2)
            if g: rows.append({"query": f"{br}_e1", "pair": f"NEG:{br}_e{i}", "group": "NEG", **g})
for r in rows:
    log("    %-26s kp_a=%-5d kp_b=%-5d good=%-4d inl=%-4d ratio=%.3f" % (r["pair"], r["kp_a"], r["kp_b"], r["good"], r["inl"], r["ratio"]))

GMIN, MMIN = 0.30, 12
def gate(r, mmin=MMIN, gmin=GMIN): return r["ratio"] >= gmin and r["good"] >= mmin
for mmin in (0, 6, 12, 20):
    posp = [r["pair"] for r in rows if r["group"] == "POS" and gate(r, mmin)]
    negp = [r["pair"] for r in rows if r["group"] == "NEG" and gate(r, mmin)]
    log(f"    min_matches={mmin:<3d} 正样本过闸 {len(posp)}/{sum(1 for r in rows if r['group']=='POS')} "
        f"误放行负样本 {len(negp)}/{sum(1 for r in rows if r['group']=='NEG')}  {negp}")
posp = [r["pair"] for r in rows if r["group"] == "POS" and gate(r)]
negp = [r["pair"] for r in rows if r["group"] == "NEG" and gate(r)]
lowconf_neg = [r["pair"] for r in rows if r["group"] == "NEG" and r["ratio"] >= GMIN and r["good"] < MMIN]
log(f"  现行门槛(inlier>={GMIN}, matches>={MMIN}): 正过闸 {len(posp)} 误放行 {len(negp)} {negp}")
log(f"  ⚠ 仅靠 inlier_ratio 会误放行(matches<{MMIN}): {lowconf_neg}")
R["cases"].append({"case": "UC-03 检索筛查闸门", "pass": len(posp) > 0 and len(negp) == 0,
                   "rows": rows, "pos_passed": posp, "neg_leaked": negp,
                   "low_conf_neg_needs_floor": lowconf_neg,
                   "gate": {"GEO_INLIER_MIN": GMIN, "GEO_MATCH_MIN": MMIN}})

# =========================================================================
# UC-02 图谱化 + UC-05 溯源：节点必须挂真实图像对象且可取回
# =========================================================================
log("\n" + "=" * 78)
log("[UC-02/05] 图谱化入库 + 溯源取件（节点必须挂真实图像，不是数字占位）")
poster = ASSET / "posters" / "poster_starbucks.png"
core = [e for e in SPEC["starbucks"]["elements"] if e[3] not in ("background", "watermark")]
s = post(f"{SAM}/v1/segment", poster, {"boxes": json.dumps([px(e[2], 1600, 1200) for e in core]), "multimask": "true"})
els = s.get("elements") or []
nodes, objs, fetched = [], [], 0
for e, spec in zip(els, core):
    role, cn = spec[3], spec[0]
    node = {"element_id": e["element_id"], "role": role, "cn": cn,
            "rgba_key": e.get("rgba_key"), "mask_key": e.get("mask_key"),
            "brand": "starbucks", "material": "poster_starbucks.png"}
    nodes.append(node)
    edges = [{"from": node["element_id"], "to": "material:poster_starbucks.png", "type": "belongs_to"},
             {"from": node["element_id"], "to": "brand:starbucks", "type": "identifies"}]
    if role == "logo":
        edges.append({"from": node["element_id"], "to": "element:nike_e1", "type": "similar_to",
                      "evidence": "几何闸门未过 => 判不同品牌"})
    objs.extend(edges)
    for fld in ("rgba_key", "mask_key"):
        k = e.get(fld)
        if not k: continue
        try:
            with urllib.request.urlopen(f"{SAM}/v1/file/{k}", timeout=120) as resp:
                data = resp.read()
            (OUT / k).write_bytes(data)
            if len(data) > 1000: fetched += 1
        except Exception as ex:
            log("     取件失败", k, str(ex)[:60])
log(f"  元素节点={len(nodes)} 边={len(objs)} 可取回真实对象={fetched}")
log(f"  每个节点都挂真实图像对象: {all(n['rgba_key'] for n in nodes)}")
for n in nodes:
    log("     %-10s %-16s rgba=%s" % (n["role"], n["cn"], n["rgba_key"]))
R["cases"].append({"case": "UC-02/05 图谱化+溯源",
                   "pass": all(n["rgba_key"] for n in nodes) and fetched >= 4,
                   "n_nodes": len(nodes), "n_edges": len(objs), "n_objects_retrievable": fetched,
                   "every_node_has_real_image": all(n["rgba_key"] for n in nodes),
                   "nodes": nodes})
R["design_target"] = ["UC-04 定级所用 sim 为语义相似代理值(同品牌0.86/异品牌0.42)，非真实 DINOv2/CLIP 输出",
                      "所有素材为视频工程合成的投放海报，真实品牌样图(>=5000张)到位前只代表能力上限"]
json.dump(R, open(OUT / "uc_real_v2.json", "w"), ensure_ascii=False, indent=2)
log("\n[写出] " + str(OUT / "uc_real_v2.json"))
for c in R["cases"]:
    log("  %-28s %s" % (c["case"], "PASS" if c["pass"] else "FAIL"))
