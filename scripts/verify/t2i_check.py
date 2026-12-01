# -*- coding: utf-8 -*-
"""UC-08 中文文本 -> 元素切图 检索（双塔文本路可行性）。
库 = 21 个元素切图（3 品牌 x 7 角色）。query = 中文自然语言描述。
看：(a) 品牌词能否命中正确品牌的 logo；(b) 角色词能否命中正确元素类型。
"""
import json, os, sys, numpy as np, cv2, torch
from PIL import Image
import cn_clip.clip as C
sys.path.insert(0, "/root/sw/tests")
from gt_spec import SPEC

ASSET = "/root/sw/assets"; dev = "cuda"
brands = ["nike", "starbucks", "cocacola"]
E = lambda b, i: f"{ASSET}/decompose/dec_{b}_e{i}.png"
cmodel, _tf = C.load_from_name("ViT-H-14", device=dev, download_root="/weights_dl")
cmodel.eval()

def clip_bgr(img):
    rgb = cv2.cvtColor(img, cv2.COLOR_BGRA2RGB) if (img.ndim == 3 and img.shape[2] == 4) else cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    x = _tf(Image.fromarray(rgb))[None].to(dev)
    with torch.no_grad():
        f = cmodel.encode_image(x)
    return (f / f.norm(dim=-1, keepdim=True))[0].cpu().numpy()

lib, meta = [], []
for b in brands:
    for i in range(1, 8):
        p = E(b, i)
        if not os.path.exists(p):
            continue
        lib.append(clip_bgr(cv2.imread(p, cv2.IMREAD_UNCHANGED)))
        name, desc, box, role, src = SPEC[b]["elements"][i - 1]
        meta.append({"id": f"{b}_e{i}", "brand": b, "role": role, "name": name})
lib = np.stack(lib)

QUERIES = [
    ("耐克标志",            "nike",      "logo"),
    ("星巴克 logo",         "starbucks", "logo"),
    ("可口可乐 商标",        "cocacola",  "logo"),
    ("运动鞋 产品图",        None,        "product"),
    ("冰饮 杯子",           None,        "product"),
    ("红色易拉罐",           None,        "product"),
    ("促销价格 标签",        None,        "badge"),
    ("SAMPLE 水印",        None,        "watermark"),
    ("品牌口号 大标题文字",   None,        "text"),
]
rows = []
for text, exp_brand, exp_role in QUERIES:
    with torch.no_grad():
        tf_ = cmodel.encode_text(C.tokenize([text]).to(dev))
    tv = (tf_ / tf_.norm(dim=-1, keepdim=True))[0].cpu().numpy()
    S = lib @ tv
    order = np.argsort(-S)
    top = [(meta[i]["id"], meta[i]["role"], round(float(S[i]), 4)) for i in order[:5]]
    hit_role = any(meta[i]["role"] == exp_role for i in order[:3])
    hit_brand = (exp_brand is None) or any(meta[i]["brand"] == exp_brand for i in order[:3])
    rows.append({"query": text, "exp_role": exp_role, "exp_brand": exp_brand,
                 "top5": top, "role_hit@3": bool(hit_role), "brand_hit@3": bool(hit_brand),
                 "top1": top[0]})
    print("%-18s role=%-9s hit@3=%-5s brand_hit@3=%-5s top1=%s" % (text, exp_role, hit_role, hit_brand, top[0]), flush=True)

nr = sum(r["role_hit@3"] for r in rows); nb = sum(r["brand_hit@3"] for r in rows)
print("\n角色命中@3 = %d/%d ; 品牌命中@3 = %d/%d" % (nr, len(rows), nb, len(rows)))
json.dump({"rows": rows, "role_hit_at3": nr, "brand_hit_at3": nb, "n": len(rows)},
          open("/root/sw/uoc_out/t2i_check.json", "w"), ensure_ascii=False, indent=2)
print("[写出] /root/sw/uoc_out/t2i_check.json")
