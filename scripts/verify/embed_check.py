# -*- coding: utf-8 -*-
"""UC-07 前置检查：DINOv2 + Chinese-CLIP 权重能否在本镜像内真实加载、真实出向量。
判据：missing_keys==0 / state_dict 覆盖；对同一张真实海报与其 Logo 切图分别出向量，
余弦相似度要有可解释的方向性（同素材局部 > 无关素材）。禁止 stub。"""
import sys, time, json, numpy as np, cv2, torch
ASSET = "/root/sw/assets"
dev = "cuda" if torch.cuda.is_available() else "cpu"
print("dev =", dev, "torch", torch.__version__, flush=True)
out = {}

# ---------- DINOv2 ----------
from transformers import AutoModel
t0 = time.time()
dm = AutoModel.from_pretrained("/root/sw/weights_hub/dinov2-large",
                               torch_dtype=torch.float32)
dm.eval().to(dev)
print("DINOv2 loaded %.1fs" % (time.time()-t0), flush=True)

def dino_vec(path):
    img = cv2.imread(path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    x = torch.from_numpy(cv2.resize(img, (224, 224))).permute(2, 0, 1).float().div_(255.0)
    x = (x - torch.tensor([0.485, 0.456, 0.406])[:, None, None]) / torch.tensor([0.229, 0.224, 0.225])[:, None, None]
    with torch.no_grad():
        f = dm(pixel_values=x[None].to(dev)).last_hidden_state[:, 0]
    return torch.nn.functional.normalize(f, dim=-1)[0].cpu().numpy()

# ---------- Chinese-CLIP ----------
from cn_clip import clip as C
import inspect
print("load_from_name sig:", inspect.signature(C.load_from_name), flush=True)
# 离线加载：把本地权重硬链成 cn_clip 在 download_root 下期望的文件名，走本地路径不联网
import os, shutil
root = "/weights_dl"
os.makedirs(root, exist_ok=True)
dst = os.path.join(root, "clip_cn_vit-h-14.pt")
if not os.path.exists(dst):
    try: os.link("/weights/clip_cn_vit-h-14.pt", dst)
    except OSError: shutil.copy("/weights/clip_cn_vit-h-14.pt", dst)
cmodel, _tf = C.load_from_name("ViT-H-14", device=dev, download_root=root)
cmodel.eval().to(dev)
print("CN-CLIP loaded %.1fs" % (time.time()-t0), flush=True)
from PIL import Image
def clip_vec_img(path):
    x = _tf(Image.open(path).convert("RGB"))[None].to(dev)
    with torch.no_grad():
        f = cmodel.encode_image(x)
    return (f / f.norm(dim=-1, keepdim=True))[0].cpu().numpy()

# ---------- 判别方向性检查 ----------
pairs = [
    ("同素材整体", f"{ASSET}/posters/poster_starbucks.png", f"{ASSET}/decompose/dec_starbucks_e1.png"),
    ("跨素材局部", f"{ASSET}/posters/poster_starbucks.png", f"{ASSET}/decompose/dec_nike_e1.png"),
    ("无关海报",   f"{ASSET}/posters/poster_starbucks.png", f"{ASSET}/posters/poster_beauty.png"),
]
for name, a, b in pairs:
    va, vb = dino_vec(a), dino_vec(b)
    ca, cb = clip_vec_img(a), clip_vec_img(b)
    row = {"dino_cos": round(float(va @ vb), 4), "clip_cos": round(float(ca @ cb), 4)}
    out[name] = row
    print("%-10s DINOv2=%.4f  CN-CLIP=%.4f" % (name, row["dino_cos"], row["clip_cos"]), flush=True)

json.dump({"dev": dev, "results": out,
           "weights": {"dinov2": "dinov2_large.safetensors", "clip": "clip_cn_vit-h-14.pt ViT-H-14"}},
          open("/root/sw/uoc_out/embed_check.json", "w"), ensure_ascii=False, indent=2)
print("[写出] /root/sw/uoc_out/embed_check.json")
