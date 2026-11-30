# -*- coding: utf-8 -*-
"""定位 mask#1 中 1200px 误块的空间位置 + 修 G5 优先级 bug 后重跑。"""
import io, json, subprocess, urllib.request
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import label as ndi_label

W, H = 1200, 800
STEP = 64
SAM = "http://spectra-sam:8090"

def geom(k):
    dy = k * STEP
    return [(180, 420 + dy), (430, 300 + dy), (470, 330 + dy), (215, 452 + dy)]

def gt_mask(k):
    m = Image.new("L", (W, H), 0)
    ImageDraw.Draw(m).polygon(geom(k), fill=255)
    return np.array(m) > 127

def box_arr(box, pad=0):
    m = np.zeros((H, W), bool)
    m[max(0,int(box[1])-pad):min(H,int(box[3])+pad+1),
       max(0,int(box[0])-pad):min(W,int(box[2])+pad+1)] = True
    return m

def iou(a, b):
    return float((a & b).sum()) / float((a | b).sum()) if (a | b).any() else 0.0

img = Image.new("RGB", (W, H), (250, 250, 250)); d = ImageDraw.Draw(img)
for k in range(3): d.polygon(geom(k), fill=(30, 30, 30))
img.save("/tmp/g6.png")
pboxes = [[179, 298, 471, 454], [179, 362, 470, 517], [179, 426, 471, 581]]
cmd = ["curl","-s","--max-time","180","-F","file=@/tmp/g6.png",
       "-F","boxes="+json.dumps(pboxes), SAM+"/v1/segment"]
resp = json.loads(subprocess.run(cmd, capture_output=True, text=True).stdout)
raw = urllib.request.urlopen(SAM + "/v1/file/" + resp["elements"][1]["mask_key"], timeout=60).read()
pred = np.array(Image.open(io.BytesIO(raw)).convert("L")) > 127
lab, n = ndi_label(pred)
comps = sorted([(int((lab == i).sum()), i) for i in range(1, n+1)], reverse=True)
stray = (lab == comps[1][1])
ys, xs = np.nonzero(stray)
print("误块 px=%d bbox=[%d,%d,%d,%d] 中心=(%d,%d)" % (comps[1][0], xs.min(), ys.min(), xs.max(), ys.max(),
      int(xs.mean()), int(ys.mean())))
print("它落在哪些 prompt 框内:", [(j, int((stray & box_arr(pb)).sum())) for j, pb in enumerate(pboxes)])
print("它落在 GT 内的比例:", ["%.3f" % (int((stray & gt_mask(j)).sum())/comps[1][0]) for j in range(3)])
print("它落在 GT 并集内的比例: %.3f" % (int((stray & (gt_mask(0)|gt_mask(1)|gt_mask(2))).sum())/comps[1][0]))
# 误块像素在原图上是什么颜色
arr = np.array(img)
cols = arr[stray]
print("误块区域原图颜色 unique(前5):", np.unique(cols.reshape(-1,3), axis=0)[:5].tolist())
print("误块 bbox 高=%d 宽=%d" % (ys.max()-ys.min()+1, xs.max()-xs.min()+1))

print("\n=== 修优先级后重跑约束：保留条件=主体落在本 prompt 框内 ===")
for k in range(3):
    predk = np.array(Image.open(io.BytesIO(
        urllib.request.urlopen(SAM + "/v1/file/" + resp["elements"][k]["mask_key"], timeout=60).read()
    )).convert("L")) > 127
    gt = gt_mask(k)
    labk, nk = ndi_label(predk)
    own = box_arr(pboxes[k])
    other = np.zeros((H, W), bool)
    for j, pb in enumerate(pboxes):
        if j != k: other |= box_arr(pb)
    con = np.zeros_like(predk)
    stats = []
    for i in range(1, nk+1):
        c = (labk == i); tot = max(1, int(c.sum()))
        in_own = int((c & own).sum()) / tot
        in_other = int((c & other).sum()) / tot
        stats.append((int(c.sum()), round(in_own, 3), round(in_other, 3)))
        if in_other > in_own:
            continue
        con |= c
    def ccig(p):
        l, nn = ndi_label(p)
        if nn == 0: return 0.0
        cs = sorted([(int((l == i).sum()), i) for i in range(1, nn+1)], reverse=True)
        return iou(l == cs[0][1], gt)
    u = ccig(predk); c2 = ccig(con)
    us = 1.0 - int((predk & gt).sum())/max(1,int(predk.sum()))
    cs = 1.0 - int((con & gt).sum())/max(1,int(con.sum()))
    print("#%d px %d->%d  IoUcc %.4f->%.4f  污染 %.3f->%.3f  %s"
          % (k, int(predk.sum()), int(con.sum()), u, c2, us, cs,
             "PASS" if (c2>=0.85 and cs<=0.15) else "FAIL"))
    print("     分量(px, 落在本框比例, 落在其它框比例) 前4:", stats[:4])
