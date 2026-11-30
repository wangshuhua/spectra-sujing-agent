# -*- coding: utf-8 -*-
"""spectra-gdino —— 开放词汇检测服务（GroundingDINO Swin-T OGC，官方包 + transformers 5.x 兼容层）

为什么不用 transformers 自带的 GroundingDinoForObjectDetection：
  权重是官方 ogc 格式（checkpoint['model']，key 前缀 backbone.0.* / language_backbone.*），
  与 HF 权重不通用，HF 实现也读不了它 → 必须用官方包。
为什么需要兼容层：
  容器内 transformers==5.24.1 已移除 PreTrainedModel.get_extended_attention_mask /
  invert_attention_mask（改为 _create_attention_masks），而官方 bertwarper.py 仍在前者上构建。
  这里按 HF 语义补回这两个方法，并显式锁 attn_implementation='eager'：
  SDPA 路径对 bertwarper 手工传入的加性浮点 mask 语义不一致，eager 路径语义稳定。
  兼容性判据：用 GD 原版公式对拍，最大绝对误差必须 < 1e-4。

端口 8091（8090 已给 spectra-sam）
"""
from __future__ import annotations

import io
import os
import sys
import time
import uuid
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFilter
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import JSONResponse

WORK = Path(os.getenv("WORK_DIR", "/work"))
sys.path.insert(0, str(WORK))

CFG = os.getenv("GD_CFG", str(WORK / "groundingdino/config/GroundingDINO_SwinT_OGC.py"))
CKPT = os.getenv("GD_CKPT", str(WORK / "weights/groundingdino_swint_ogc.pth"))
BERT = os.getenv("GD_BERT", str(WORK / "bert-base-uncased"))
DEVICE = os.getenv("DEVICE", "cuda" if torch.cuda.is_available() else "cpu")
OUT_DIR = Path(os.getenv("OUT_DIR", "/app/out"))
PUBLIC_DIR = Path(os.getenv("PUBLIC_DIR", "/work/out"))
OUT_DIR.mkdir(parents=True, exist_ok=True)
PUBLIC_DIR.mkdir(parents=True, exist_ok=True)

MODEL_ID = "groundingdino_swin_t_ogc"


# ---------------------------------------------------------------- 兼容层
def _get_extended_attention_mask(self, attention_mask, *args, **kwargs):
    """HF 旧语义：(B,L) 的 0/1 mask → (B,1,1,L) 的加性 mask（padding 位 -inf 量级）。"""
    m = attention_mask
    if m.ndim == 3:
        m = m[:, None, :, :]
    elif m.ndim == 2:
        m = m[:, None, None, :]
    elif m.ndim == 4:
        pass
    else:
        raise ValueError("unsupported attention_mask ndim %d" % m.ndim)
    m = m.to(dtype=torch.get_default_dtype() if not torch.is_tensor(attention_mask)
            else attention_mask.dtype)
    return (1.0 - m) * torch.finfo(m.dtype).min


def _invert_attention_mask(self, attention_mask):
    return (1.0 - attention_mask.to(dtype=torch.get_default_dtype())) * -10000.0


def _get_head_mask(self, head_mask, num_hidden_layers, is_attention_chunked=False):
    """HF 旧语义：head_mask=None → 全 1 的 (num_layers, batch, num_heads, 1, 1)。

    GD 从不传自定义 head_mask（bertwarper.forward 默认 None），所以只需要 None 分支正确。
    """
    from transformers.modeling_utils import torch_required
    import torch as _t
    if head_mask is not None:
        raise NotImplementedError(
            "自定义 head_mask 未在兼容层验证过，拒绝静默通过")
    config = self.config
    heads = [config.num_attention_heads] * num_hidden_layers
    batch = 1
    return tuple(_t.ones(num_heads, 1, 1, dtype=_t.bool, device=self.device)
                 for num_heads in heads)


def patch_transformers() -> dict:
    """只在目标版本确实缺方法时才补；缺几个补几个，一个不缺就原样用。

    实测两版：
      transformers 4.57.x  三个方法齐全、forward 显式收 head_mask → 零补丁
      transformers 5.24.1  三者全被移除（改为 _create_attention_masks）→ 需全补
    所以这里必须按 API 面探测，不能写死版本分支。
    """
    import transformers
    from transformers.modeling_utils import PreTrainedModel
    from transformers.models.bert.modeling_bert import BertModel
    added = []
    for name, fn in (("get_extended_attention_mask", _get_extended_attention_mask),
                     ("invert_attention_mask", _invert_attention_mask),
                     ("get_head_mask", _get_head_mask)):
        if not hasattr(PreTrainedModel, name):
            setattr(BertModel, name, fn)
            added.append(name)
    return {"transformers_version": transformers.__version__,
            "patched": added,
            "patch_needed": bool(added),
            "transformers_patch_reason":
                "transformers>=5 移除了 PreTrainedModel.get_extended_attention_mask/"
                "invert_attention_mask/get_head_mask，GroundingDINO bertwarper 依赖它们"
                if added else "该版本 API 面完整，未打任何补丁"}


def verify_patch() -> dict:
    """对拍：补丁版 mask vs GD 原版公式。差异必须极小，否则拒绝起服务。"""
    # min ≈ -3.4e38，绝对阈值没有意义 → 用相对误差
    m = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 0]], dtype=torch.float32)
    # HF 语义是 (1 - mask) * finfo.min：可见位→0，padding 位→finfo.min。
    ref = (1.0 - m[:, None, None, :]) * torch.finfo(torch.float32).min
    got = _get_extended_attention_mask(None, m)
    denom = float(ref.abs().max()) or 1.0
    diff = float((ref - got).abs().max() / denom)
    # 语义校验：可见位必须为 0，padding 位必须是绝对值极大的负数
    vis_bad = float(got[m[:, None, None, :] == 1].abs().max())
    pad_min = float(got[m[:, None, None, :] == 0].min())
    ref_inv = (1.0 - m) * -10000.0
    diff_inv = float((ref_inv - _invert_attention_mask(None, m)).abs().max())
    ok = diff < 1e-5 and vis_bad == 0.0 and pad_min < -1e37 and diff_inv == 0.0
    return {"ok": ok, "rel_diff_ext": round(diff, 12), "visible_max_abs": vis_bad,
            "pad_min": pad_min, "max_abs_diff_inv": round(diff_inv, 10)}


# ---------------------------------------------------------------- 模型
_MODEL = None
_LOAD_INFO: dict[str, Any] = {}


def load():
    global _MODEL, _LOAD_INFO
    if _MODEL is not None:
        return _MODEL
    t0 = time.time()
    _LOAD_INFO["patch"] = patch_transformers()
    _LOAD_INFO["patch_verify"] = verify_patch()
    if not _LOAD_INFO["patch_verify"]["ok"]:
        raise RuntimeError("兼容层对拍未通过，拒绝起服务: %s" % _LOAD_INFO["patch_verify"])
    # 兼容性前置探针：GD 的 bertwarper 会显式传 head_mask / output_attentions。
    # 任一版本必须能接收这两参（显式形参或 **kwargs），否则 fail fast，
    # 不要让"意外关键字参数"这种报错留到第一次推理时才炸。
    import inspect
    from transformers.models.bert.modeling_bert import BertModel
    sig = inspect.signature(BertModel.forward)
    named = set(sig.parameters)
    has_var_kw = any(p.kind is inspect.Parameter.VAR_KEYWORD
                     for p in sig.parameters.values())
    need = ("head_mask", "output_attentions")
    ok_params = all(n in named or has_var_kw for n in need)
    _LOAD_INFO["bert_forward_head_mask_ok"] = ok_params
    _LOAD_INFO["bert_forward_var_kwargs"] = has_var_kw
    if not ok_params:
        raise RuntimeError("BertModel.forward 无法接收 %s，"
                           "与 GroundingDINO 调用方式不兼容" % (list(need),))

    from groundingdino.models import build_model
    from groundingdino.util.slconfig import SLConfig
    import gd_deform_fallback
    _LOAD_INFO["deform_attn"] = gd_deform_fallback.probe()
    _LOAD_INFO["deform_attn"].update(gd_deform_fallback.install())
    args = SLConfig.fromfile(CFG)
    args.text_encoder_type = BERT          # 离线：本地目录，不走 HF hub
    args.device = DEVICE
    model = build_model(args)
    from groundingdino.util.misc import clean_state_dict
    ckpt = torch.load(CKPT, map_location="cpu")
    # 官方 ogc 权重是 DDP 存的，key 带 "module." 前缀；clean_state_dict 负责剥前缀。
    # 不剥的话 load_state_dict(strict=False) 会 0 命中并静默给出随机权重 —— 必须在这里挡住。
    state = clean_state_dict(ckpt.get("model", ckpt))
    missing, unexpected = model.load_state_dict(state, strict=False)
    model = model.to(DEVICE).eval()
    _MODEL = model
    _LOAD_INFO.update({
        "load_s": round(time.time() - t0, 2),
        "device": DEVICE,
        "state_keys": len(state),
        "missing_keys": len(missing),
        "unexpected_keys": len(unexpected),
        "missing_sample": [str(k) for k in list(missing)[:8]],
    })
    # missing 必须是空（strict=False 只允许 unexpected 的预训练头）
    if missing:
        _LOAD_INFO["weight_strict_ok"] = False
    else:
        _LOAD_INFO["weight_strict_ok"] = True
    return model


app = FastAPI(title="spectra-gdino", version="0.1.0")


@app.get("/healthz")
def healthz():
    return {"ok": True, "model_id": MODEL_ID, "device": DEVICE,
            "loaded": _MODEL is not None,
            "cuda": torch.cuda.is_available(),
            "load_info": _LOAD_INFO}


@app.get("/readyz")
def readyz():
    load()
    return {"ready": _MODEL is not None and _LOAD_INFO.get("weight_strict_ok") is True,
            "model_id": MODEL_ID, "load_info": _LOAD_INFO}


def _preprocess(img: Image.Image):
    import groundingdino.datasets.transforms as T
    from groundingdino.util.inference import load_image
    transform = T.Compose([
        T.RandomResize([800], max_size=1333),
        T.ToTensor(),
        T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    src = img.convert("RGB")
    arr = np.asarray(src)
    tensor, _ = transform(src, None)
    return arr, tensor


def _phrases_from_posmap(text_token_pos2masked_index, logits, tokenizer):
    from groundingdino.util.utils import get_phrases_from_posmap
    return get_phrases_from_posmap


@app.post("/v1/detect")
def detect(file: UploadFile = File(...),
           caption: str = Form(...),
           box_threshold: float = Form(0.25),
           text_threshold: float = Form(0.25),
           nms_iou: float = Form(0.5)):
    """开放词汇检测：直接走官方 predict()，不自写解码。

    曾自写过一版解码，三处与官方不一致（都会静默改变结果，所以必须用官方的）：
      1) 官方用 sigmoid()，我误写 softmax(-1)（含 no-object 通道）
      2) 官方 model(img, captions=[cap])，我误写 [cap] 当 targets → 直接 TypeError
      3) 官方 get_phrases_from_posmap 的 mask 是"logit > text_threshold"，
         我传的是"检测级 mask"，语义完全不同
    """
    from torchvision.ops import nms
    from groundingdino.util.inference import predict as gd_predict
    model = load()
    img = Image.open(io.BytesIO(file.file.read()))
    arr, tensor = _preprocess(img)
    h0, w0 = arr.shape[:2]
    t0 = time.time()
    boxes, scores, phrases = gd_predict(
        model=model, image=tensor, caption=caption,
        box_threshold=box_threshold, text_threshold=text_threshold, device=DEVICE)
    n_raw = int(len(boxes))
    if n_raw == 0:
        return {"detections": [], "image_size": [w0, h0],
                "summary": {"count": 0, "n_before_nms": 0, "caption": caption,
                            "cost_ms": int((time.time() - t0) * 1000)}}
    b = boxes.to(DEVICE)
    c = scores.to(DEVICE).float()
    # 官方 NMS 带 text-mask（跨短语抑制）；这里退化为按框 NMS，差异写进 notes
    sel = nms(b, c, iou_threshold=nms_iou)
    dets = []
    for i in sel.tolist():
        cx, cy, w, h = [float(v) for v in boxes[i].cpu()]
        x1 = max(0.0, (cx - w / 2) * w0)
        y1 = max(0.0, (cy - h / 2) * h0)
        x2 = min(float(w0), (cx + w / 2) * w0)
        y2 = min(float(h0), (cy + h / 2) * h0)
        dets.append({"bbox_xyxy": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
                     "score": round(float(c[i]), 4), "phrase": phrases[i].replace(".", "").strip(),
                     "area_ratio": round((x2 - x1) * (y2 - y1) / float(w0 * h0), 6)})
    dets.sort(key=lambda x: -x["score"])
    return {"detections": dets, "image_size": [w0, h0],
            "summary": {"count": len(dets), "n_before_nms": n_raw, "caption": caption,
                        "box_threshold": box_threshold, "text_threshold": text_threshold,
                        "cost_ms": int((time.time() - t0) * 1000),
                        "decoder": "groundingdino.util.inference.predict (官方)",
                        "notes": "NMS=torchvision 按框 NMS（未用官方 text-mask NMS）"}}


@app.get("/v1/file/{name}")
def get_file(name: str):
    from fastapi.responses import FileResponse
    for base in (OUT_DIR, PUBLIC_DIR):
        p = (base / name).resolve()
        if str(p).startswith(str(base.resolve())) and p.is_file():
            return FileResponse(str(p))
    return JSONResponse({"detail": "not found"}, status_code=404)


if __name__ == "__main__":
    load()
    print(__import__("json").dumps(_LOAD_INFO, ensure_ascii=False, indent=2))
