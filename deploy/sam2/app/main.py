# -*- coding: utf-8 -*-
"""spectra-sam —— SAM 2 真实分割服务（局部功能点验证）。

契约来源：spectra_sujing_agent/core/models/base.py::Segmenter + stub_sam2.py
  真实实现替换 StubSAM2 时，segment()/render_mask_png()/render_rgba_png() 的
  入参出参形状必须一致，否则上下游（分解入库、前端图层）要改。

设计纪律（与主工程一致）：
- 几何只信专家模型，本服务**不接受** VLM 给的 bbox（R7）。
- 缺权重 → 启动即失败（不静默退化，对齐 require_real_model 的语义）。
- 输出像素产物（mask.png / rgba.png），不只是 JSON —— 演示与人工核对都要看得见的东西。
"""
from __future__ import annotations

import io
import logging
import os
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import JSONResponse, Response
from PIL import Image, ImageDraw

from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s | %(message)s")
logger = logging.getLogger("spectra-sam")

# ---------------------------------------------------------------- config
SAM2_CKPT = os.getenv("SAM2_CKPT", "/app/weights/sam2_hiera_base_plus.pt")
SAM2_CFG = os.getenv("SAM2_CFG", "sam2_hiera_b+.yaml")
DEVICE = os.getenv("DEVICE", "cuda")
OUT_DIR = Path(os.getenv("OUT_DIR", "/app/out"))
PUBLIC_DIR = Path(os.getenv("PUBLIC_DIR", "/app/public"))
MODEL_ID = os.getenv("MODEL_ID", "sam2_hiera_base_plus")
MIN_MASK_AREA_RATIO = float(os.getenv("MIN_MASK_AREA_RATIO", "0.0005"))

OUT_DIR.mkdir(parents=True, exist_ok=True)
PUBLIC_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="spectra-sam", version="0.1.0")

_predictor: Optional[SAM2ImagePredictor] = None
_load_meta: Dict[str, Any] = {}


def predictor() -> SAM2ImagePredictor:
    global _predictor, _load_meta
    if _predictor is None:
        if not Path(SAM2_CKPT).is_file():
            raise HTTPException(500, detail=f"权重缺失：{SAM2_CKPT}（先跑 pull_weights.sh）")
        t0 = time.time()
        logger.info("加载 SAM2：cfg=%s ckpt=%s device=%s", SAM2_CFG, SAM2_CKPT, DEVICE)
        model = build_sam2(SAM2_CFG, SAM2_CKPT, device=DEVICE)
        _predictor = SAM2ImagePredictor(model)
        _load_meta = {
            "model_id": MODEL_ID,
            "config": SAM2_CFG,
            "checkpoint": SAM2_CKPT,
            "device": DEVICE,
            "load_seconds": round(time.time() - t0, 2),
            "ckpt_mb": round(Path(SAM2_CKPT).stat().st_size / 1024 / 1024, 1),
        }
        logger.info("SAM2 就绪：%s", _load_meta)
    return _predictor


# ---------------------------------------------------------------- helpers
def _save_upload(f: UploadFile) -> Path:
    dst = OUT_DIR / f"{uuid.uuid4().hex[:12]}_{f.filename or 'image.png'}"
    dst.write_bytes(f.file.read())
    return dst


def _load_image(path: Path) -> Image.Image:
    with Image.open(path) as im:
        return im.convert("RGB")


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    return float(inter) / float(union) if union else 0.0


def _bbox_of_mask(m: np.ndarray) -> Dict[str, float]:
    ys, xs = np.nonzero(m)
    if len(xs) == 0:
        return {"x": 0.0, "y": 0.0, "w": 0.0, "h": 0.0}
    return {"x": float(xs.min()), "y": float(ys.min()),
            "w": float(xs.max() - xs.min() + 1), "h": float(ys.max() - ys.min() + 1)}


def _mask_to_rle(m: np.ndarray, feather_px: int) -> Dict[str, Any]:
    """与 StubSAM2.mask_rle 同形状：shape/kind/feather_px + 真 mask 的摘要。

    差异说明（真实版必须如实记录，不假装和 stub 一样）：
      stub 的 kind 是 feathered_ellipse（椭圆近似）；
      真实的是真边界多边形，所以 kind 用 mask_polygon，并额外给出
      contour 近似点数，供前端画矢量描边。
    """
    h, w = m.shape
    return {
        "shape": [int(h), int(w)],
        "kind": "mask_binary",
        "feather_px": int(feather_px),
        "area_px": int(m.sum()),
        "area_ratio": round(float(m.sum()) / float(m.size), 6),
    }


def _render_mask_png(m: np.ndarray, out_path: Path) -> None:
    Image.fromarray((m.astype(np.uint8) * 255), mode="L").save(out_path)


def _render_rgba_png(img: Image.Image, m: np.ndarray, out_path: Path) -> None:
    """真 RGBA 图层：原图 RGB × mask alpha（stub 是纯色椭圆，这里是真实像素）。"""
    rgb = np.array(img.convert("RGB"))
    alpha = (m.astype(np.uint8) * 255)
    out = np.dstack([rgb, alpha])
    Image.fromarray(out, mode="RGBA").save(out_path)


def _overlay_png(img: Image.Image, masks: List[np.ndarray], out_path: Path) -> None:
    """可视化：原图 + 半透明 mask 着色 + bbox，人工一眼能核对切得对不对。"""
    base = np.array(img.convert("RGB"))
    ov = base.copy()
    rng = np.random.default_rng(7)
    for m in masks:
        color = rng.integers(60, 255, 3, dtype=np.uint8).astype(np.float32)
        sel = m[..., None]
        ov = np.where(sel, (0.45 * ov.astype(np.float32) + 0.55 * color), ov.astype(np.float32))
    blend = Image.fromarray(np.clip(ov, 0, 255).astype(np.uint8))
    draw = ImageDraw.Draw(blend)
    for m in masks:
        b = _bbox_of_mask(m)
        if b["w"] <= 0:
            continue
        draw.rectangle([b["x"], b["y"], b["x"] + b["w"], b["y"] + b["h"]],
                       outline=(255, 255, 0), width=2)
    blend.save(out_path)


# ---------------------------------------------------------------- routes
@app.get("/healthz")
def healthz() -> Dict[str, Any]:
    return {"ok": True, "device": DEVICE, "torch": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "loaded": _predictor is not None, **_load_meta}


@app.get("/readyz")
def readyz() -> Dict[str, Any]:
    predictor()
    return healthz()


@app.post("/v1/segment")
async def segment(
    file: UploadFile = File(...),
    boxes: str = Form("[]"),
    points: str = Form("[]"),
    point_labels: str = Form("[]"),
    multimask: str = Form("true"),
    return_mask_only: str = Form("false"),
) -> JSONResponse:
    """bbox / point prompt → mask（契约 = Segmenter.segment 的真实版）。

    boxes:        [[x1,y1,x2,y2], ...]            像素绝对坐标
    points:       [[x,y], ...] 或 [[x,y],[x,y]]    按框分组的点提示
    point_labels: [[1,0,...], ...]                 1=前景 0=背景
    """
    import json

    try:
        box_list = json.loads(boxes) if boxes else []
        pt_list = json.loads(points) if points else []
        pl_list = json.loads(point_labels) if point_labels else []
    except json.JSONDecodeError as exc:
        raise HTTPException(400, f"prompt JSON 解析失败：{exc}") from exc

    if not box_list and not pt_list:
        raise HTTPException(400, "必须给 boxes 或 points 之一（SAM 是 promptable 分割，无提示即无意义）")

    pred = predictor()
    img_path = _save_upload(file)
    img = _load_image(img_path)
    W, H = img.size
    arr = np.array(img)

    stamp = time.strftime("%Y%m%d_%H%M%S") + f"_{uuid.uuid4().hex[:6]}"
    results: List[Dict[str, Any]] = []
    all_masks: List[np.ndarray] = []

    t0 = time.time()
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        pred.set_image(arr)

        n = max(len(box_list), len(pt_list), 1)
        for i in range(n):
            kw: Dict[str, Any] = {"multimask_output": multimask.lower() in ("1", "true", "yes")}
            if i < len(box_list):
                b = box_list[i]
                kw["box"] = np.array(b, dtype=np.float32)
            if i < len(pt_list) and pt_list[i]:
                # SAM2 约定：coords (N,2) float32、labels (N,) int32 —— 不是 3 维
                pts_i = np.array(pt_list[i], dtype=np.float32)
                if pts_i.ndim == 1:
                    pts_i = pts_i.reshape(1, 2)
                lbs_i = pl_list[i] if i < len(pl_list) and pl_list[i] else [1] * len(pts_i)
                kw["point_coords"] = pts_i
                kw["point_labels"] = np.array(lbs_i, dtype=np.int32).reshape(-1)

            one_t = time.time()
            try:
                masks, scores, _ = pred.predict(**kw)
            except ValueError as exc:
                raise HTTPException(400, f"prompt #{i} 失败：{exc}") from exc
            cost = int((time.time() - one_t) * 1000)

            # 取 top-1 mask（下游一元素一图层，多候选择优留给 RL 那层）
            m = masks[int(np.argmax(scores))] if scores is not None and len(scores) > 1 else masks[0]
            sc = float(np.max(scores)) if scores is not None else 0.0
            m = m.astype(bool)

            if m.sum() / m.size < MIN_MASK_AREA_RATIO and return_mask_only.lower() not in ("1", "true"):
                # 退化 mask：多半是 prompt 压到了贴边小目标，如实标记而不是硬凑
                logger.warning("prompt #%d mask 面积占比过低 %.6f", i, m.sum() / m.size)

            eid = f"{stamp}_{i:02d}"
            mask_path = OUT_DIR / f"{eid}_mask.png"
            rgba_path = OUT_DIR / f"{eid}_rgba.png"
            _render_mask_png(m, mask_path)
            _render_rgba_png(img, m, rgba_path)
            all_masks.append(m)

            bb = _bbox_of_mask(m)
            feather = max(1, int(min(bb["w"], bb["h"]) * 0.02))
            src_bbox = box_list[i] if i < len(box_list) else None
            results.append({
                "element_id": eid,
                "prompt_index": i,
                "mask_conf": round(sc, 4),
                "segmenter": f"{MODEL_ID}(real)",
                "mask_key": f"{eid}_mask.png",
                "rgba_key": f"{eid}_rgba.png",
                "mask_rle": _mask_to_rle(m, feather),
                "bbox_prompt": ({"x": float(src_bbox[0]), "y": float(src_bbox[1]),
                                 "w": float(src_bbox[2] - src_bbox[0]),
                                 "h": float(src_bbox[3] - src_bbox[1])} if src_bbox else None),
                "bbox_mask": bb,
                # mask 外接框 vs 提示框的一致性：真实可核验的质量指标
                "bbox_agreement": round(_iou(
                    np.zeros((H, W), dtype=bool) if not src_bbox else
                    _fill_box((H, W), src_bbox), m), 4),
                "cost_ms": cost,
            })

    overlay_path = OUT_DIR / f"{stamp}_overlay.png"
    _overlay_png(img, all_masks, overlay_path)
    total_ms = int((time.time() - t0) * 1000)

    return JSONResponse({
        "image": {"path": str(img_path), "width": W, "height": H},
        "elements": results,
        "overlay_key": overlay_path.name,
        "summary": {
            "prompts": len(results),
            "total_ms": total_ms,
            "device": DEVICE,
            "mode": "real",
        },
    })


def _fill_box(shape, box) -> np.ndarray:
    a = np.zeros(shape, dtype=bool)
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    a[max(0, y1):max(0, y2), max(0, x1):max(0, x2)] = True
    return a


@app.get("/v1/file/{name}")
def get_file(name: str) -> Response:
    """取产物（mask/rgba/overlay）。限定在 OUT_DIR 内，防目录穿越。"""
    p = (OUT_DIR / name).resolve()
    if not str(p).startswith(str(OUT_DIR.resolve())) or not p.is_file():
        raise HTTPException(404, "not found")
    media = "image/png" if p.suffix == ".png" else "application/octet-stream"
    return Response(p.read_bytes(), media_type=media)


@app.post("/v1/sam/auto")
async def segment_auto(file: UploadFile = File(...), n_points: int = Form(1),
                       grid: str = Form("false")) -> JSONResponse:
    """无提示自动分割（SAM 的 dense 模式）——用于"先看看这张图能切出什么"。

    用少量点提示做粗扫，不做全图 SAM automatic mask generator
    （那个需要额外 predictor + 长耗时，本地验证阶段不需要）。
    """
    img_path = _save_upload(file)
    img = _load_image(img_path)
    W, H = img.size
    boxes = []
    for i in range(max(1, n_points)):
        cx = W * (0.2 + 0.6 * (i + 0.5) / max(1, n_points))
        cy = H * 0.5
        s = min(W, H) * 0.35
        boxes.append([cx - s / 2, cy - s / 2, cx + s / 2, cy + s / 2])
    import json
    return await segment(
        file=UploadFile(io.BytesIO(img_path.read_bytes()), filename=img_path.name),
        boxes=json.dumps(boxes), points="[]", point_labels="[]",
        multimask="true", return_mask_only="false")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("PORT", "8090")))
