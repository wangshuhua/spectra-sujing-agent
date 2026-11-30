# -*- coding: utf-8 -*-
"""G9：重叠带归属需要外部先验 —— 实测"沿主轴顺序切分"能否修好 #1。

已确立（实测）：
  * 三条的 AABB 两两 IoU=0.508 > 0.5 → prompt 冗余
  * #1 越界 1200px 同时 100% 落在 prompt#1 与 prompt#2 框内 → 纯几何无从判别
  * R2 专属区域不可行：中间框专属区只剩 65px（被上下框吃掉 99.6%）
  * GD 的 exclude 语法无效（background/canvas/page/[BOX] 同时命中整图与整标志）
本脚本检验"顺序先验"这一条最弱的额外信息够不够：
  先验：GD 的部件框已按主轴(y)排序 → 第 k 个部件只属于第 k 段。
  做法：把相邻两框的重叠带按主轴中点切开，各半归一方；mask 分量主体落在谁的
        地盘就判给谁。若这能把 #1 污染率从 0.131 压到 ≤0.15 且 IoUcc≥0.85 → 成立。
"""
import io
import json
import subprocess
import urllib.request

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import label as ndi_label

W, H = 1200, 800
STEP, THICK = 64, 44
SAM = "http://spectra-sam:8090"
GD = "http://127.0.0.1:8091"


def geom(k):
    dy = k * STEP
    return [(180, 420 + dy), (430, 300 + dy), (470, 330 + dy), (215, 452 + dy)]


def gt_mask(k):
    m = Image.new("L", (W, H), 0)
    ImageDraw.Draw(m).polygon(geom(k), fill=255)
    return np.array(m) > 127


def iou(a, b):
    return float((a & b).sum()) / float((a | b).sum()) if (a | b).any() else 0.0


def largest_cc_iou(pred, gt):
    lab, n = ndi_label(pred)
    if n == 0:
        return 0.0
    s = max([(int((lab == i).sum()), i) for i in range(1, n + 1)])
    return iou(lab == s[1], gt)


def post(url, files=None, data=None):
    cmd = ["curl", "-s", "--max-time", "180"]
    for f in (files or []):
        cmd += ["-F", f]
    for x in (data or []):
        cmd += ["-F", x]
    cmd += [url]
    p = subprocess.run(cmd, capture_output=True, text=True)
    if not p.stdout.strip():
        raise RuntimeError("empty %s" % url)
    return json.loads(p.stdout)


def main():
    ps = [geom(k) for k in range(3)]
    img = Image.new("RGB", (W, H), (250, 250, 250))
    d = ImageDraw.Draw(img)
    for p in ps:
        d.polygon(p, fill=(30, 30, 30))
    img.save("/tmp/g9.png")

    det = post(GD + "/v1/detect", files=["file=@/tmp/g9.png"],
               data=["caption=stripe .", "box_threshold=0.15", "text_threshold=0.25"])
    ds = sorted(det["detections"], key=lambda x: x["bbox_xyxy"][1])
    thin = [x for x in ds if (x["bbox_xyxy"][3] - x["bbox_xyxy"][1]) < 200]
    boxes = [[int(v) for v in x["bbox_xyxy"]] for x in thin]
    print("按主轴(y)排序后的部件框(顺序先验即来自此排序):", boxes)

    # 构造"地盘"：相邻两框重叠带按主轴中点劈开
    terr = [np.zeros((H, W), bool) for _ in boxes]
    for i, b in enumerate(boxes):
        terr[i][b[1]:b[3] + 1, b[0]:b[2] + 1] = True
    for i in range(len(boxes) - 1):
        a, c = boxes[i], boxes[i + 1]
        ylo, yhi = max(a[1], c[1]), min(a[3], c[3])
        if yhi <= ylo:
            continue
        mid = (ylo + yhi) // 2
        # 重叠带 [ylo,mid) 归上一部件，[mid,yhi] 归下一部件
        terr[i][ylo:mid, :] = True
        terr[i + 1][ylo:mid, :] = False
        terr[i][mid:yhi + 1, :] = False
        terr[i + 1][mid:yhi + 1, :] = True
    print("各部件地盘像素:", [int(t.sum()) for t in terr])

    resp = post(SAM + "/v1/segment", files=["file=@/tmp/g9.png"],
                data=["boxes=" + json.dumps(boxes)])
    masks = []
    for el in resp["elements"]:
        raw = urllib.request.urlopen(SAM + "/v1/file/" + el["mask_key"], timeout=60).read()
        masks.append(np.array(Image.open(io.BytesIO(raw)).convert("L")) > 127)

    print("\n=== 按地盘仲裁（分量判给像素占比最高的地盘）===")
    final = [np.zeros((H, W), bool) for _ in boxes]
    reassign = []
    for i, pred in enumerate(masks):
        lab, n = ndi_label(pred)
        for j in range(1, n + 1):
            c = (lab == j)
            tot = max(1, int(c.sum()))
            shares = [int((c & t).sum()) / tot for t in terr]
            win = int(np.argmax(shares))
            if win == i:
                final[i] |= c
            else:
                reassign.append((i, win, int(c.sum()), [round(s, 2) for s in shares]))
                final[win] |= c
    for r in reassign:
        if r[2] > 200:
            print("  mask#%d 的 %dpx 分量 → 改判给部件#%d  地盘占比=%s" % (r[0], r[2], r[1], r[3]))

    print("\n%-4s %-40s" % ("", "基线(仅框) → 地盘仲裁后"))
    ok_all = True
    rows = []
    for i in range(3):
        gt = gt_mask(i)
        b_cc = largest_cc_iou(masks[i], gt)
        b_stray = 1.0 - int((masks[i] & gt).sum()) / max(1, int(masks[i].sum()))
        c_cc = largest_cc_iou(final[i], gt)
        c_stray = 1.0 - int((final[i] & gt).sum()) / max(1, int(final[i].sum()))
        cross = max((iou(final[i], gt_mask(j)) for j in range(3) if j != i), default=0.0)
        ok = c_cc >= 0.85 and c_stray <= 0.15 and c_cc > cross
        ok_all = ok_all and ok
        print("#%d px %d->%d  IoUcc %.4f->%.4f  污染 %.3f->%.3f  跨部件 %.3f  %s"
              % (i, int(masks[i].sum()), int(final[i].sum()), b_cc, c_cc, b_stray, c_stray,
                 cross, "PASS" if ok else "FAIL"))
        rows.append({"part": i, "before_iou_cc": round(b_cc, 4), "after_iou_cc": round(c_cc, 4),
                     "before_stray": round(b_stray, 4), "after_stray": round(c_stray, 4),
                     "cross_part": round(cross, 4), "pass": bool(ok)})
    print("\nG9 顺序先验仲裁:", "PASS" if ok_all else "FAIL")
    json.dump({"rows": rows, "pass": bool(ok_all),
               "assumption": "顺序先验：GD 部件框按主轴排序后，第 k 个部件只属于第 k 段。"
                             "该先验在真实品牌图上需要业务侧提供层序/阅读序，非模型自动推得",
               "reassigned": reassign},
              open("/work/g9_report.json", "w"), ensure_ascii=False, indent=2)
    print("报告 -> /work/g9_report.json")


if __name__ == "__main__":
    main()
