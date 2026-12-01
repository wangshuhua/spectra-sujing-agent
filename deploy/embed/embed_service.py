# -*- coding: utf-8 -*-
"""spectra-embed —— 双塔表征服务（DINOv2 ViT-L/14 + Chinese-CLIP ViT-H-14）

契约与 spectra-sam(:8090) / spectra-gdino(:8091) 同构：
    POST /v1/embed   form: file=图片, tower=dino|clip|both, bbox=x,y,w,h(可选)
                     → {model, dims, vector | {dino:[...], clip:[...]}, meta}
    POST /v1/embed_text  form: text=中文文本 → {model, dims, vector}（仅 CLIP 有文本塔）
    GET  /healthz /readyz /v1/models

★ 三个实测踩过的坑（改这里前务必读，全部会在权重加载期炸）：
1. DINOv2 走 HF 离线目录：/weights_hub/dinov2-large/{config.json,model.safetensors}。
   config.json 的 image_size 必须是 **518** —— 该权重 pos_embed 是 [1,1370,1024]（37×37+cls/register），
   沿用默认 224(→257) 会 size mismatch。
2. transformers 不跟随软链读权重：safetensors 必须 **硬链(ln)或复制**，不能 ln -s。
3. cn_clip 1.6.0 按"文件名"找权重：download_root 下必须存在 **clip_cn_vit-h-14.pt**
   （由 weights_all/ 下真实权重硬链而来），再用 load_from_name("ViT-H-14", download_root=...)。

★ 归一化红线（实测）：两塔原始输出**都不是**单位向量（CLIP ‖v‖≈24.94、DINOv2 CLS ‖v‖≈43.49）。
  下游 COSINE 索引按"已归一化"契约消费，所以**服务端必须显式 L2 归一化**，否则相似度整体失真。
  维度锁 1024（R8），与 pgvector/Milvus 索引一次建好、不做动态扩维。
"""
from __future__ import annotations

import io
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import numpy as np
import torch
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import JSONResponse
from PIL import Image

DEVICE = os.getenv("DEVICE", "cuda" if torch.cuda.is_available() else "cpu")
DINO_DIR = os.getenv("DINO_DIR", "/weights_hub/dinov2-large")
DINO_INPUT = int(os.getenv("DINO_INPUT", "518"))          # ← 必须 518，见文件头坑 1
CLIP_NAME = os.getenv("CLIP_NAME", "ViT-H-14")
CLIP_ROOT = os.getenv("CLIP_ROOT", "/weights_dl")          # ← 需含 clip_cn_vit-h-14.pt，坑 3
VECTOR_DIM = int(os.getenv("VECTOR_DIM", "1024"))
DINO_MODEL_ID = "dinov2_vitl14"
CLIP_MODEL_ID = "chinese_clip_vit_h14"

app = FastAPI(title="spectra-embed", version="1.0.0")
_STATE: Dict[str, Any] = {"dino": None, "clip": None, "clip_tf": None,
                          "loaded_at": None, "errors": {}}

_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], "float32")
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], "float32")


def _l2(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n else v


def _decode(data: bytes) -> Image.Image:
    img = Image.open(io.BytesIO(data))
    return img.convert("RGBA" if img.mode in ("RGBA", "LA", "P") else "RGB")


def _crop(img: Image.Image, bbox: Optional[str]) -> Image.Image:
    """bbox 语义与分解服务一致：x,y,w,h 像素。透明图层先贴白底，避免 alpha 稀释表征。"""
    if img.mode == "RGBA":
        base = Image.new("RGB", img.size, (255, 255, 255))
        base.paste(img, mask=img.split()[-1])
        img = base
    if not bbox:
        return img
    try:
        x, y, w, h = [float(v) for v in bbox.replace(" ", "").split(",")[:4]]
    except ValueError:
        raise ValueError(f"bbox 需为 x,y,w,h，收到 {bbox!r}")
    W, H = img.size
    x0, y0 = max(0, int(x)), max(0, int(y))
    x1, y1 = min(W, int(x + w)), min(H, int(y + h))
    if x1 - x0 < 8 or y1 - y0 < 8:
        raise ValueError(f"bbox 裁出的区域过小：{(x1 - x0, y1 - y0)}")
    return img.crop((x0, y0, x1, y1))


def load_dino() -> None:
    from transformers import AutoModel
    model = AutoModel.from_pretrained(DINO_DIR, torch_dtype=torch.float32)
    _STATE["dino"] = model.eval().to(DEVICE)
    print(f"[embed] DINOv2 就绪 device={DEVICE} input={DINO_INPUT}", flush=True)


def load_clip() -> None:
    import cn_clip.clip as C
    need = Path(CLIP_ROOT) / "clip_cn_vit-h-14.pt"
    if not need.exists():
        raise FileNotFoundError(
            f"{need} 不存在。cn_clip 按文件名找权重（坑 3）：用**硬链**准备，勿用 ln -s ——"
            f" `ln /root/sw/spectra-sam/weights_all/clip_cn_vit-h-14.pt {need}`"
        )
    model, tf = C.load_from_name(CLIP_NAME, device=DEVICE, download_root=CLIP_ROOT)
    _STATE["clip"], _STATE["clip_tf"] = model.eval(), tf
    print(f"[embed] Chinese-CLIP 就绪 device={DEVICE} name={CLIP_NAME}", flush=True)


@app.on_event("startup")
def _startup() -> None:
    t0 = time.time()
    for key, fn in (("dino", load_dino), ("clip", load_clip)):
        try:
            fn()
        except Exception as exc:  # 单塔失败不拖垮另一塔：/v1/models 会如实标 unavailable
            _STATE["errors"][key] = f"{type(exc).__name__}: {exc}"
            print(f"[embed] {key} 加载失败：{_STATE['errors'][key]}", flush=True)
    _STATE["loaded_at"] = round(time.time() - t0, 2)


@app.get("/healthz")
def healthz():
    return {"status": "ok", "device": DEVICE, "vector_dim": VECTOR_DIM}


@app.get("/readyz")
def readyz():
    ready = [k for k in ("dino", "clip") if _STATE[k] is not None]
    body = {"status": "ready" if len(ready) == 2 else "degraded",
            "ready_towers": ready, "errors": _STATE["errors"],
            "load_seconds": _STATE["loaded_at"]}
    return JSONResponse(body, status_code=200 if ready else 503)


@app.get("/v1/models")
def models():
    return {"models": [
        {"tower": DINO_MODEL_ID, "dim": VECTOR_DIM, "metric": "COSINE",
         "available": _STATE["dino"] is not None,
         "text_tower": False, "input_size": DINO_INPUT},
        {"tower": CLIP_MODEL_ID, "dim": VECTOR_DIM, "metric": "COSINE",
         "available": _STATE["clip"] is not None, "text_tower": True},
    ]}


def _embed_dino(img: Image.Image) -> List[float]:
    from torchvision import transforms
    x = transforms.Compose([transforms.Resize((DINO_INPUT, DINO_INPUT)),
                            transforms.ToTensor(),
                            transforms.Normalize(_IMAGENET_MEAN.tolist(), _IMAGENET_STD.tolist())])(img)
    with torch.no_grad():
        out = _STATE["dino"](pixel_values=x[None].to(DEVICE)).last_hidden_state[:, 0]
    v = out[0].float().cpu().numpy()
    if v.shape[0] != VECTOR_DIM:
        raise RuntimeError(f"DINOv2 出维度 {v.shape[0]} != 契约 {VECTOR_DIM}（R8 维度锁）")
    return _l2(v).astype("float32").tolist()


def _embed_clip_image(img: Image.Image) -> List[float]:
    x = _STATE["clip_tf"](img)[None].to(DEVICE)
    with torch.no_grad():
        f = _STATE["clip"].encode_image(x)
    v = (f / f.norm(dim=-1, keepdim=True))[0].float().cpu().numpy()
    if v.shape[0] != VECTOR_DIM:
        raise RuntimeError(f"CLIP 出维度 {v.shape[0]} != 契约 {VECTOR_DIM}（R8 维度锁）")
    return v.astype("float32").tolist()


def _embed_clip_text(text: str) -> List[float]:
    import cn_clip.clip as C
    x = C.tokenize([text]).to(DEVICE)   # 长度由 CLIP 模型配置决定，勿硬编码（52 会崩）
    with torch.no_grad():
        f = _STATE["clip"].encode_text(x)
    return _l2((f / f.norm(dim=-1, keepdim=True))[0].float().cpu().numpy()).astype("float32").tolist()


@app.post("/v1/embed")
def embed(file: UploadFile = File(...),
          tower: str = Form("both"),
          bbox: str = Form("")):
    if _STATE["dino"] is None and _STATE["clip"] is None:
        return JSONResponse({"error": "no tower loaded", "details": _STATE["errors"]}, status_code=503)
    try:
        img = _crop(_decode(file.file.read()), bbox or None)
    except Exception as exc:
        return JSONResponse({"error": f"image/bbox 解析失败: {exc}"}, status_code=400)

    t0 = time.time()
    out: Dict[str, Any] = {"file": file.filename, "dims": VECTOR_DIM, "metric": "COSINE",
                           "normalized": True, "bbox": bbox or None}
    vectors: Dict[str, List[float]] = {}
    errors: Dict[str, str] = {}
    if tower in ("dino", "both"):
        if _STATE["dino"] is None:
            errors["dino"] = _STATE["errors"].get("dino", "not loaded")
        else:
            vectors["dino"] = _embed_dino(img)
    if tower in ("clip", "both"):
        if _STATE["clip"] is None:
            errors["clip"] = _STATE["errors"].get("clip", "not loaded")
        else:
            vectors["clip"] = _embed_clip_image(img)
    if errors and not vectors:
        return JSONResponse({"error": "requested tower unavailable", "details": errors}, status_code=503)

    out["vectors"] = vectors
    out["elapsed_ms"] = int((time.time() - t0) * 1000)
    if errors:
        out["partial_errors"] = errors
    return out


@app.post("/v1/embed_text")
def embed_text(text: str = Form(...), tower: str = Form(CLIP_MODEL_ID)):
    if _STATE["clip"] is None:
        return JSONResponse({"error": "CLIP 文本塔不可用", "details": _STATE["errors"]}, status_code=503)
    if not (text or "").strip():
        return JSONResponse({"error": "text 为空"}, status_code=400)
    t0 = time.time()
    return {"model": CLIP_MODEL_ID, "dims": VECTOR_DIM, "metric": "COSINE", "normalized": True,
            "vector": _embed_clip_text(text.strip()),
            "elapsed_ms": int((time.time() - t0) * 1000)}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("PORT", "8092")))
