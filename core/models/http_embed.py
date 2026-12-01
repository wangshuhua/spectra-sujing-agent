"""真实双塔表征客户端（HTTP 调 spectra-embed :8092）—— 替代 stub_dinov2 / stub_chinese_clip。

为什么是 HTTP 客户端而不是在业务进程里加载权重：
  与 spectra-sam(:8090)/spectra-gdino(:8091) 同构——业务节点(spectra-decompose)无 GPU，
  权重常驻在 GPU 节点的独立服务里；换 GPU 卡 / 换权重只动服务侧，业务侧零改动。

契约（deploy/embed/embed_service.py，已用真权重在 153 实测）：
  POST /v1/embed      file + tower(dino|clip|both) + bbox("x,y,w,h")  → vectors.{dino,clip}
  POST /v1/embed_text text                                            → vector（仅 CLIP 有文本塔）

归一化：**服务端**已做 L2（实测原始输出 CLIP ‖v‖≈24.94、DINOv2 ‖v‖≈43.49，不归一化会整体失真）。
本客户端只做兜底再归一化 + 维度校验，绝不静默放行错误维度（R8 维度锁）。

失败语义：真实服务不可用时**抛错**，不回落到伪向量。
  —— 静默降级到 stub 会让"真模型跑出来的分数"和"假分数"混在同一批结果里，
     筛查定级就不可信了（这是比挂掉更糟的失败）。要回落请显式设 EMBED_USE_REAL=false。
"""
from __future__ import annotations

import logging
import os
import threading
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import requests

from config import EMBED_BASE, MODEL_SERVICE_TIMEOUT, VECTOR_DIM
from core.models.base import fingerprint

logger = logging.getLogger(__name__)


class EmbedServiceError(RuntimeError):
    """表征服务不可用/返回不合契约。"""


class HttpEmbedder:
    """DINOv2 / Chinese-CLIP 共用客户端；tower 决定取哪一路向量。"""

    dim = VECTOR_DIM

    def __init__(self, base: str = "", tower: str = "dino", model_id: str = "",
                 has_text_tower: bool = False) -> None:
        self.base = (base or EMBED_BASE).rstrip("/")
        self.tower = tower
        self.name = model_id or {"dino": "dinov2_vitl14", "clip": "chinese_clip_vit_h14"}.get(tower, tower)
        self.has_text_tower = has_text_tower
        self._lock = threading.Lock()
        self._warned_local_path = False
        if not self.base:
            raise EmbedServiceError(
                f"{self.name} 需要 EMBED_BASE（如 http://10.0.40.153:8092）。"
                f"未部署真实服务请保持 MODELS_STUB=true 用 stub。"
            )

    # ----------------------------------------------------------------- 底层
    def _post(self, path: str, *, files=None, data: Optional[dict] = None) -> dict:
        url = f"{self.base}{path}"
        try:
            resp = requests.post(url, files=files, data=data or {}, timeout=MODEL_SERVICE_TIMEOUT)
        except requests.RequestException as exc:
            raise EmbedServiceError(f"{self.name} 调用 {url} 失败：{exc}") from exc
        if resp.status_code != 200:
            raise EmbedServiceError(f"{self.name} {url} → HTTP {resp.status_code}: {resp.text[:200]}")
        try:
            return resp.json()
        except ValueError as exc:
            raise EmbedServiceError(f"{self.name} {url} 返回非 JSON：{resp.text[:120]}") from exc

    def _check(self, vec: Sequence[float], expect_dim: Optional[int] = None) -> List[float]:
        arr = np.asarray(vec, dtype="float32")
        want = expect_dim or self.dim
        if arr.ndim != 1 or arr.shape[0] != want:
            raise EmbedServiceError(
                f"{self.name} 返回维度 {arr.shape} != 契约 {want}（R8：维度混用要整库重建，绝不放行）"
            )
        n = float(np.linalg.norm(arr))
        if n == 0:
            raise EmbedServiceError(f"{self.name} 返回零向量")
        return (arr / n).astype("float32").tolist()   # 兜底归一化（服务端已归一化，这里幂等）

    def _resolve_local(self, image_ref: str) -> str:
        """image_ref 允许是本地路径 / 对象存储 key。key 取不到文件时报错而不是编个向量。"""
        if image_ref and os.path.isfile(image_ref):
            return image_ref
        raise EmbedServiceError(
            f"{self.name} 拿不到图片文件：{image_ref!r}。"
            f"真实模式必须能读到像素（对象存储 key 需先落到本地临时文件，见 embed 侧 store.local_path）。"
        )

    def _read_bytes(self, image_ref: str) -> bytes:
        """支持 http(s):// —— 让远程服务直接读对象存储 URL，避免本机再下一份。"""
        if image_ref.startswith(("http://", "https://")):
            try:
                r = requests.get(image_ref, timeout=MODEL_SERVICE_TIMEOUT)
            except requests.RequestException as exc:
                raise EmbedServiceError(f"{self.name} 下载图片失败 {image_ref}: {exc}") from exc
            if r.status_code != 200:
                raise EmbedServiceError(f"{self.name} 下载图片 HTTP {r.status_code}: {image_ref}")
            return r.content
        return open(self._resolve_local(image_ref), "rb").read()

    # ----------------------------------------------------------------- 协议
    def embed_image(self, image_path: str,
                    bbox: Optional[Tuple[float, float, float, float]] = None,
                    **kwargs) -> List[float]:
        """bbox 语义同分解服务：(x, y, w, h) 像素。服务端负责裁切与 RGBA 贴白底。"""
        payload = {"tower": self.tower}
        if bbox is not None:
            payload["bbox"] = ",".join(str(round(float(v), 2)) for v in bbox)
        body = self._post("/v1/embed",
                         files={"file": (os.path.basename(str(image_path)) or "x.png",
                                         self._read_bytes(image_path), "application/octet-stream")},
                         data=payload)
        vectors = body.get("vectors") or {}
        if self.tower not in vectors:
            raise EmbedServiceError(f"{self.name} 响应缺少 vectors.{self.tower}：{str(body)[:200]}")
        return self._check(vectors[self.tower])

    def embed_text(self, text: str) -> List[float]:
        if not self.has_text_tower:
            raise NotImplementedError(
                f"{self.name} 没有文本塔；中文文本→图检索请用 chinese_clip_vit_h14。")
        body = self._post("/v1/embed_text", data={"text": text})
        return self._check(body.get("vector") or [])

    def embed_batch(self, items: List[Dict[str, object]]) -> List[List[float]]:
        """逐条调用（服务端未开批量端点）。失败即抛出，不做半批静默成功。"""
        return [self.embed_image(str(i["image_path"]), i.get("bbox")) for i in items]  # type: ignore[arg-type]

    def similarity(self, vec_a: List[float], vec_b: List[float]) -> float:
        a, b = np.asarray(vec_a, "float32"), np.asarray(vec_b, "float32")
        return float((a / max(np.linalg.norm(a), 1e-9)) @ (b / max(np.linalg.norm(b), 1e-9)))

    def ready(self) -> dict:
        try:
            r = requests.get(f"{self.base}/readyz", timeout=MODEL_SERVICE_TIMEOUT)
            return {"ok": r.status_code == 200, **(r.json() if r.headers.get("content-type", "").startswith("application/json") else {})}
        except requests.RequestException as exc:
            return {"ok": False, "error": str(exc)}


def make_dino_embedder(base: str = "") -> HttpEmbedder:
    return HttpEmbedder(base=base, tower="dino", model_id="dinov2_vitl14", has_text_tower=False)


def make_clip_embedder(base: str = "") -> HttpEmbedder:
    return HttpEmbedder(base=base, tower="clip", model_id="chinese_clip_vit_h14", has_text_tower=True)




__all__ = ["HttpEmbedder", "EmbedServiceError", "make_dino_embedder", "make_clip_embedder", "fingerprint"]
