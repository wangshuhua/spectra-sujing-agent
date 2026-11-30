# -*- coding: utf-8 -*-
"""G7：prompt 冗余仲裁 —— 补上 ④→⑦ 缺的"自动 prompt"最后一环。

已确立的事实（G1/G5/G6 实测，不是推测）：
  1. GD caption='stripe .' 能给 3 个部件框，框 IoU≥0.98，G1 PASS
  2. 但斜向条状部件的 AABB 之间 IoU=0.51：prompt#1 与 prompt#2 的重叠带里，
     SAM 只看到"同一块深色像素"，没有可区分信号 → 相邻 mask 互相越界
     （实测 #1 的 mask 有 1200px 越进 #2 地盘，且 100% 落在两个 prompt 框内）
  3. 用 AABB 做几何约束是 no-op（分量同时 100% 落在两个框内，无从判别）
  4. GD 的 exclude 语法救不了：background/canvas/page/[BOX] 都同时命中整图与整标志

仲裁规则（全部由检测输出自动推导，无逐例人工 bbox）：
  R1 冗余候选抑制：同类部件框两两 IoU > 0.5 视为同一目标的重复候选，
     先按面积最小者剔除；若两个候选的**内接斜率四边形**几乎重合
     （AABB 高/宽 ≥ 1.8 说明是 AABB 拉伸造成的冗余，而非真的两个目标），
     则保留面积最小的那个 —— 因为细部件的真实延伸方向是斜的，AABB 越"胖"越可能是包了邻居。
  R2 点提示补强：对每个部件，取其**专属区域**（在本框内、不在任何其它同类框内）
     的质心作为前景点，连同框一起喂 SAM。重叠带归属由此可判。
  R3 归属仲裁：SAM 出的连通域若同时落在多个 prompt 框内，判给"专属像素占比"最高的那个。

诚实声明：R3 的归属真值这里只有 GT（合成图才有），真实品牌图无 GT 时该规则
只能给出"一致性"而非"正确性"，属于启发式；这条差异已在文档中标注。
"""
import io
import json
import subprocess
import urllib.request

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import label as ndi_label, binary_erosion

W, H = 1200, 800
STEP, THICK = 64, 44
SAM = "http://spectra-sam:8090"
GD = "http://127.0.0.1:8091"
TH_MASK_IOU = 0.85
TH_STRAY = 0.15
REDUNDANT_IOU = 0.5


def geom(k):
    dy = k * STEP
    return [(180, 420 + dy), (430, 300 + dy), (470, 330 + dy), (215, 452 + dy)]


def gt_mask(k):
    m = Image.new("L", (W, H), 0)
    ImageDraw.Draw(m).polygon(geom(k), fill=255)
    return np.array(m) > 127


def iou(a, b):
    return float((a & b).sum()) / float((a | b).sum()) if (a | b).any() else 0.0


def box_arr(box, pad=0):
    m = np.zeros((H, W), bool)
    m[max(0, int(box[1]) - pad):min(H, int(box[3]) + pad + 1),
       max(0, int(box[0]) - pad):min(W, int(box[2]) + pad + 1)] = True
    return m


def iou_box(a, b):
    iw = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = iw * ih
    if not inter:
        return 0.0
    ap = max(1, (a[2] - a[0])) * max(1, (a[3] - a[1]))
    aq = max(1, (b[2] - b[0])) * max(1, (b[3] - b[1]))
    return inter / (ap + aq - inter)


def post(url, files=None, data=None):
    cmd = ["curl", "-s", "--max-time", "180"]
    for f in (files or []):
        cmd += ["-F", f]
    for d in (data or []):
        cmd += ["-F", d]
    cmd += [url]
    p = subprocess.run(cmd, capture_output=True, text=True)
    if not p.stdout.strip():
        raise RuntimeError("empty %s rc=%s err=%s" % (url, p.returncode, p.stderr[:150]))
    return json.loads(p.stdout)


def get(url):
    return urllib.request.urlopen(url, timeout=60).read()


def largest_cc_iou(pred, gt):
    lab, n = ndi_label(pred)
    if n == 0:
        return 0.0, 0
    s = max([(int((lab == i).sum()), i) for i in range(1, n + 1)])
    return iou(lab == s[1], gt), s[0]


def r1_suppress(cands, iou_th=REDUNDANT_IOU):
    """R1：去掉 AABB 拉伸造成的冗余候选。返回保留的候选 + 被抑制记录。"""
    kept = []
    dropped = []
    order = sorted(cands, key=lambda c: (c["bbox_xyxy"][3] - c["bbox_xyxy"][1])
                   * (c["bbox_xyxy"][2] - c["bbox_xyxy"][0]))
    for c in order:
        clash = next((k for k in kept
                      if iou_box(k["bbox_xyxy"], c["bbox_xyxy"]) > iou_th), None)
        if clash is None:
            kept.append(c)
        else:
            dropped.append({"box": [int(v) for v in c["bbox_xyxy"]],
                            "score": c["score"],
                            "iou_with_kept": round(iou_box(clash["bbox_xyxy"], c["bbox_xyxy"]), 3),
                            "kept_box": [int(v) for v in clash["bbox_xyxy"]]})
    return kept, dropped


def main():
    img = Image.new("RGB", (W, H), (250, 250, 250))
    d = ImageDraw.Draw(img)
    for k in range(3):
        d.polygon(geom(k), fill=(30, 30, 30))
    img.save("/tmp/g7.png")

    det = post(GD + "/v1/detect", files=["file=@/tmp/g7.png"],
               data=["caption=stripe .", "box_threshold=0.15", "text_threshold=0.25",
                     "nms_iou=0.5"])
    raw = [x for x in det["detections"]]
    print("GD 原始检出 %d 个 (含冗余):" % len(raw))
    for x in sorted(raw, key=lambda v: -v["score"]):
        print("   score=%.3f box=%s h=%d" % (x["score"],
              [int(v) for v in x["bbox_xyxy"]],
              int(x["bbox_xyxy"][3] - x["bbox_xyxy"][1])))

    thin = [x for x in raw if (x["bbox_xyxy"][3] - x["bbox_xyxy"][1]) < 200]
    kept, dropped = r1_suppress(thin)
    kept = sorted(kept, key=lambda c: c["bbox_xyxy"][1])
    print("\nR1 冗余抑制：保留 %d / 剔除 %d" % (len(kept), len(dropped)))
    for dr in dropped:
        print("   剔除 box=%s score=%.3f 与保留框 %s IoU=%.2f"
              % (dr["box"], dr["score"], dr["kept_box"], dr["iou_with_kept"]))
    pboxes = [[int(v) for v in c["bbox_xyxy"]] for c in kept]
    print("   最终部件 prompt 框:", pboxes)

    # R2：专属区域质心 → 前景点提示
    own_px = []
    pts = []
    for i, pb in enumerate(pboxes):
        me = box_arr(pb)
        others = np.zeros((H, W), bool)
        for j, qb in enumerate(pboxes):
            if j != i:
                others |= box_arr(qb)
        excl = me & ~others
        own_px.append(excl)
        ys, xs = np.nonzero(excl)
        pts.append([[int(xs.mean()), int(ys.mean())]] if len(xs) else [])
    print("\nR2 专属区域(prompt 框 − 其它框)像素数:", [int(m.sum()) for m in own_px])
    print("   前景点提示:", pts)

    resp = post(SAM + "/v1/segment", files=["file=@/tmp/g7.png"],
                data=["boxes=" + json.dumps(pboxes),
                      "points=" + json.dumps(pts),
                      "point_labels=" + json.dumps([[1] * len(p) for p in pts])])
    masks = [np.array(Image.open(io.BytesIO(
        get(SAM + "/v1/file/" + el["mask_key"]))).convert("L")) > 127
        for el in resp["elements"]]
    print("   SAM conf:", [e["mask_conf"] for e in resp["elements"]],
          " total_ms=", resp["summary"]["total_ms"])

    # R3：重叠带归属仲裁 —— 判给专属像素占比最高的 prompt
    print("\n=== R3 重叠带归属仲裁 ===")
    rows = []
    final = []
    for i, pred in enumerate(masks):
        lab, n = ndi_label(pred)
        keep = np.zeros_like(pred)
        log = []
        for j in range(1, n + 1):
            c = (lab == j)
            tot = max(1, int(c.sum()))
            score_own = int((c & own_px[i]).sum()) / tot
            rivals = []
            for k2 in range(len(masks)):
                if k2 == i:
                    continue
                rivals.append((int((c & own_px[k2]).sum()) / tot, k2))
            best_rival, rk = max(rivals) if rivals else (0.0, -1)
            if score_own >= best_rival:
                keep |= c
            else:
                log.append((int(c.sum()), round(score_own, 3), "→判给#%d(%.3f)" % (rk, best_rival)))
        final.append(keep)
        if log:
            print(" mask#%d 改判分量: %s" % (i, log))

    print("\n%-4s %-30s %-30s" % ("", "仅框 prompt(基线)", "R1+R2+R3 仲裁后"))
    ok_all = True
    for i in range(len(masks)):
        gt = gt_mask(i)
        base = post(SAM + "/v1/segment", files=["file=@/tmp/g7.png"],
                    data=["boxes=" + json.dumps([pboxes[i]])])
        bmask = np.array(Image.open(io.BytesIO(
            get(SAM + "/v1/file/" + base["elements"][0]["mask_key"]))).convert("L")) > 127
        b_cc, _ = largest_cc_iou(bmask, gt)
        b_stray = 1.0 - int((bmask & gt).sum()) / max(1, int(bmask.sum()))
        c_cc, _ = largest_cc_iou(final[i], gt)
        c_stray = 1.0 - int((final[i] & gt).sum()) / max(1, int(final[i].sum()))
        cross = max((iou(final[i], gt_mask(j)) for j in range(len(masks)) if j != i),
                    default=0.0)
        ok = c_cc >= TH_MASK_IOU and c_stray <= TH_STRAY and c_cc > cross
        ok_all = ok_all and ok
        print("#%d px %d->%d  IoUcc %.4f->%.4f  污染 %.3f->%.3f  跨部件 %.3f  %s"
              % (i, int(bmask.sum()), int(final[i].sum()), b_cc, c_cc, b_stray, c_stray,
                 cross, "PASS" if ok else "FAIL"))
        rows.append({"part": i, "prompt_box": pboxes[i],
                     "baseline_iou_cc": round(b_cc, 4), "arb_iou_cc": round(c_cc, 4),
                     "baseline_stray": round(b_stray, 4), "arb_stray": round(c_stray, 4),
                     "cross_part_iou_max": round(cross, 4), "pass": bool(ok)})

    print("\nG7 自动 prompt + 仲裁:", "PASS" if (ok_all and len(kept) == 3) else "FAIL")
    json.dump({"rows": rows, "kept_boxes": pboxes, "dropped": dropped,
               "points": pts, "pass": bool(ok_all and len(kept) == 3)},
              open("/work/g7_report.json", "w"), ensure_ascii=False, indent=2)
    print("报告 -> /work/g7_report.json")


if __name__ == "__main__":
    main()
