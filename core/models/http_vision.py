# -*- coding: utf-8 -*-
"""真实检测/分割客户端（HTTP 调 spectra-gdino :8091 / spectra-sam :8090）。

为什么必须有这一层（153 上实测暴露的决定性缺陷）
--------------------------------------------------
stub 检测器**不看像素**：它按 prompt 顺序在图上划确定性假框
（见 stub_grounding_dino._PROMPT_SHAPE），于是

    logo_nike.png（1400×1000，真 logo 在 x≈925..1250 / y≈115..280）

被"检测"出来的 12 个框全部落在白底上：
    实测 bbox=(952,40,392,40) 与 (58,846,124,89) 两块区域的 uniqRGB = 1（纯白）

后果是连锁的，而且**每一步都不报错**：
  1) 元素子图 = 纯白 × 椭圆 alpha（render_rgba_png 忠实地裁了原图，原图那里就是白的）
  2) 真双塔对纯白图算出的向量彼此高度相似 → 检索侧无论 top_k 多大都召不回真品牌参照
     （实测 dino 路对 ref_brands 的最高 cos 只有 0.17，真参照根本没进 top-20）
  3) 几何校验拿到的是白块 → inlier_ratio=0 → final_score 恒 0 → 全批 risk=low

看起来像"多模态模型不行/检索召回差"，实际是**检测这一环没有真的看图**。
同一张图打真 Grounding DINO 服务：`brand logo` 框 [925,115,1250,280] score=0.56，
SAM2  refine 后 mask area_ratio=0.035、bbox_agreement=0.92 —— 元素位置完全正确。

契约（deploy/gdino/gd_service.py、deploy/sam2/app/main.py，均已在 153 真权重跑通）：
  POST :8091/v1/detect  file + caption + box_threshold/text_threshold
                        → {detections:[{bbox_xyxy,score,phrase,area_ratio}], image_size}
  POST :8090/v1/segment file + boxes("[[x1,y1,x2,y2],...]")
                        → {elements:[{mask_key,rgba_key,mask_rle,bbox_prompt,bbox_mask,
                                      bbox_agreement,mask_conf}], image}

失败语义与 http_embed 一致：**抛错，不静默回落 stub**。
静默回落会让"真检测框"和"假框"混进同一批元素，筛查定级就整体不可信了。
要回落请显式设 DETECTOR_USE_REAL=false / SEGMENTER_USE_REAL=false。
"""
from __future__ import annotations

import json
import logging
import os
from typing import Dict, List, Optional, Sequence, Tuple

import requests

from config import MODEL_SERVICE_TIMEOUT

logger = logging.getLogger(__name__)

# phrase（Grounding DINO 自由文本）→ 五类元素闭集。
# 顺序敏感：先匹配到的赢，所以"水印/文字"要排在"标识"之前——
# "brand logo watermark" 这类复合短语的真实归属是水印，不是标识。
_PHRASE_CATEGORY: Tuple[Tuple[str, str], ...] = (
    ("watermark", "水印文字"),
    ("水印", "水印文字"),
    ("text overlay", "水印文字"),
    ("logo", "标识"),
    ("trademark", "标识"),
    ("标识", "标识"),
    ("brand", "标识"),
    ("person", "人物"),
    ("人物", "人物"),
    ("product", "商品"),
    ("商品", "商品"),
    ("background", "背景图"),
    ("背景", "背景图"),
)


# 背景框被判定为"整图"的面积阈值：超过就不当作可反查的元素（见 detect 内注释）。
BACKGROUND_MAX_AREA_RATIO = 0.75


def phrase_to_category(phrase: str) -> str:
    low = (phrase or "").lower()
    for key, cat in _PHRASE_CATEGORY:
        if key in low:
            return cat
    return "商品"          # 开放词汇检测出的未知物体：宁归中性类目，不编造"标识"


class VisionServiceError(RuntimeError):
    """检测/分割服务不可用或返回不合契约。"""


def _read_bytes(image_ref: str) -> bytes:
    """image_ref = 本地路径 或 http(s) URL；key 取不到文件就报错，绝不编造结果。"""
    if isinstance(image_ref, bytes):
        return image_ref
    ref = str(image_ref or "")
    if ref.startswith(("http://", "https://")):
        try:
            r = requests.get(ref, timeout=MODEL_SERVICE_TIMEOUT)
        except requests.RequestException as exc:
            raise VisionServiceError(f"下载图片失败 {ref}: {exc}") from exc
        if r.status_code != 200:
            raise VisionServiceError(f"下载图片 HTTP {r.status_code}: {ref}")
        return r.content
    if ref and os.path.isfile(ref):
        with open(ref, "rb") as fp:
            return fp.read()
    raise VisionServiceError(
        f"真实模型服务需要读到像素，拿不到文件：{ref!r}"
        "（对象存储 key 请先经 store.local_path 落到本地临时文件）")


def _post(base: str, path: str, *, name: str, files=None, data: Optional[dict] = None) -> dict:
    url = f"{base.rstrip('/')}{path}"
    try:
        resp = requests.post(url, files=files, data=data or {}, timeout=MODEL_SERVICE_TIMEOUT)
    except requests.RequestException as exc:
        raise VisionServiceError(f"{name} 调用 {url} 失败：{exc}") from exc
    if resp.status_code != 200:
        raise VisionServiceError(f"{name} {url} → HTTP {resp.status_code}: {resp.text[:200]}")
    try:
        return resp.json()
    except ValueError as exc:
        raise VisionServiceError(f"{name} {url} 返回非 JSON：{resp.text[:120]}") from exc


# =========================================================================
# 检测：Grounding DINO 1.5
# =========================================================================
class HttpGroundingDINO:
    """真开放词汇检测器（契约同 StubGroundingDINO.detect）。"""

    name = "grounding_dino_1_5(real)"

    def __init__(self, base: str, box_threshold: float = 0.25,
                 text_threshold: float = 0.25) -> None:
        if not base:
            raise VisionServiceError("HttpGroundingDINO 需要 base（如 http://10.0.40.153:8091）")
        self.base = base.rstrip("/")
        self.box_threshold = box_threshold
        self.text_threshold = text_threshold

    def detect(self, image_path: str, prompts: Sequence[str],
               width: int = 1200, height: int = 800) -> List[dict]:
        # caption 用 " . " 连接：Grounding DINO 的官方短语分隔符，
        # 写成逗号会被当成一个长短语，短语级 sigmoid 直接失真。
        caption = " . ".join(str(p) for p in prompts if str(p).strip())
        if not caption:
            return []
        body = _post(self.base, "/v1/detect", name=self.name,
                     files={"file": (os.path.basename(str(image_path)) or "x.png",
                                     _read_bytes(image_path), "application/octet-stream")},
                     data={"caption": caption,
                           "box_threshold": self.box_threshold,
                           "text_threshold": self.text_threshold})
        dets = body.get("detections") or []
        img_size = body.get("image_size") or [width, height]
        try:
            w0, h0 = float(img_size[0]), float(img_size[1])
        except Exception:                          # noqa: BLE000  脏尺寸退回入参
            w0, h0 = float(width), float(height)
        out: List[dict] = []
        for d in dets:
            box = d.get("bbox_xyxy") or []
            if len(box) != 4:
                continue
            x1, y1, x2, y2 = [float(v) for v in box]
            w, h = x2 - x1, y2 - y1
            if w <= 2 or h <= 2:                   # 退化框不进元素账
                continue
            phrase = str(d.get("phrase") or "")
            # ★ 整图尺寸的"背景"框不进元素账。
            #   真 Grounding DINO 对 `background scene` 几乎必然回一个铺满全图的框，
            #   而它的 conf 常常**高于**真 logo 框（nike 素材实测：背景 0.557 vs
            #   brand logo 0.510）。它一旦进候选，就在 IoU 合并里以"整图"的身份
            #   把真 logo 吃掉（背景 vs 真 logo 的 IoU≈0.03 本不该合并，
            #   但背景 vs 假 OCR 角标 IoU≈0.90 会先合并、再顶掉角标），
            #   最终这张图里唯一"有真像素"的元素就是一张原图缩略 —— 检索必然空转。
            #   背景图层对反查没有信息量（它就是原图本身），所以直接丢。
            area_ratio = float(d.get("area_ratio") or 0.0)
            if not area_ratio and w0 > 0 and h0 > 0:
                area_ratio = (w * h) / (w0 * h0)
            if phrase_to_category(phrase) == "背景图" and area_ratio >= BACKGROUND_MAX_AREA_RATIO:
                logger.info("[gdino-real] 丢弃整图背景框 phrase=%r area_ratio=%.3f",
                            phrase, area_ratio)
                continue
            out.append({
                "bbox": {"x": round(x1, 2), "y": round(y1, 2),
                         "w": round(w, 2), "h": round(h, 2)},
                "conf": round(float(d.get("score") or 0.0), 4),
                "label": phrase,
                "category": phrase_to_category(phrase),
                "phrase": phrase,
                "source_path": "text",
                "detector": self.name,
                "image_size": [w0, h0],
            })
        out.sort(key=lambda d: d["conf"], reverse=True)
        logger.info("[gdino-real] %s caption=%r → %d boxes", os.path.basename(str(image_path)),
                    caption[:60], len(out))
        return out

    def ready(self) -> dict:
        try:
            r = requests.get(f"{self.base}/readyz", timeout=MODEL_SERVICE_TIMEOUT)
            return {"ok": r.status_code == 200}
        except requests.RequestException as exc:
            return {"ok": False, "error": str(exc)}


# =========================================================================
# 分割：SAM 2
# =========================================================================
class HttpSAM2:
    """真分割器（契约同 StubSAM2.segment / render_mask_png / render_rgba_png）。"""

    name = "sam2_hiera_base_plus(real)"
    # ★ 契约标记：本渲染器的 rgba 只能来自服务侧算好的 mask（缺 mask 必显式失败）。
    #   分解层据此决定"无 mask 的候选"是否换渲染器（见 app.decompose.service
    #   ._fallback_renderer）。用显式标记而不是类名嗅探：改名不会静默降级真 mask。
    REQUIRES_SERVICE_RGBA = True

    def __init__(self, base: str, out_dir: str = "") -> None:
        if not base:
            raise VisionServiceError("HttpSAM2 需要 base（如 http://10.0.40.153:8090）")
        self.base = base.rstrip("/")
        # 服务把 mask/rgba PNG 写在它自己的 /app/out，用 GET /v1/file/{name} 取回。
        # out_dir 为本机落盘目录（默认系统临时目录），保证下游"有真实可视产物"。
        self.out_dir = out_dir or os.path.join(os.path.dirname(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "files", "sam_tmp")
        os.makedirs(self.out_dir, exist_ok=True)

    def segment(self, image_path: str, prompts: List[dict],
                width: int = 1200, height: int = 800) -> List[dict]:
        """prompts: detect() 的输出 → 每个候选框附真 mask（bbox_mask 是 mask 的外接框）。"""
        if not prompts:
            return []
        boxes = []
        for item in prompts:
            b = item["bbox"]
            boxes.append([float(b["x"]), float(b["y"]),
                          float(b["x"]) + float(b["w"]), float(b["y"]) + float(b["h"])])
        body = _post(self.base, "/v1/segment", name=self.name,
                     files={"file": (os.path.basename(str(image_path)) or "x.png",
                                     _read_bytes(image_path), "application/octet-stream")},
                     data={"boxes": json.dumps(boxes), "multimask": "false"})
        elements = body.get("elements") or []
        results: List[dict] = []
        for el in elements:
            idx = int(el.get("prompt_index") or 0)
            if not (0 <= idx < len(prompts)):
                logger.warning("[sam2-real] prompt_index=%s 越界（候选 %d 个），跳过该 mask",
                               idx, len(prompts))
                continue
            item = prompts[idx]
            bbox_mask = el.get("bbox_mask") or {}
            bbox_prompt = el.get("bbox_prompt") or {}
            # 送 embedding 的子图必须按 **mask 外接框** 裁：
            # 提示框（检测框）通常比 mask 大一圈，按提示框裁会把大量背景带进向量，
            # 相似度被背景稀释（这是"真检测 + 真分割"之后剩下的最后一个稀释源）。
            def _pick(k: str) -> Optional[dict]:
                src = bbox_mask if k == "mask" else bbox_prompt
                if isinstance(src, dict) and {"x", "y", "w", "h"} <= set(src):
                    if float(src.get("w") or 0) > 4 and float(src.get("h") or 0) > 4:
                        return {kk: float(src[kk]) for kk in ("x", "y", "w", "h")}
                return None
            tight = _pick("mask") or _pick("prompt") or dict(item["bbox"])
            rle = el.get("mask_rle") or {}
            results.append({
                **item,
                "bbox": tight,
                "bbox_prompt": bbox_prompt or dict(item["bbox"]),
                "bbox_mask": bbox_mask or {},
                "bbox_agreement": el.get("bbox_agreement"),
                "mask_rle": {**rle,
                             "kind": rle.get("kind", "mask_binary"),
                             "feather_px": int(rle.get("feather_px") or 0)},
                "mask_conf": float(el.get("mask_conf") or item.get("conf") or 0.0),
                "mask_key": el.get("mask_key") or "",
                "rgba_key": el.get("rgba_key") or "",
                "segmenter": self.name,
            })
        logger.info("[sam2-real] %s prompts=%d → %d masks（device=%s）",
                    os.path.basename(str(image_path)), len(prompts), len(results),
                    (body.get("summary") or {}).get("device"))
        return results

    # -- 可视产物：从服务侧取回真 mask / rgba PNG -----------------------
    def _fetch(self, remote_key: str, out_path: str) -> bool:
        if not remote_key:
            return False
        try:
            r = requests.get(f"{self.base}/v1/file/{remote_key}", timeout=MODEL_SERVICE_TIMEOUT)
        except requests.RequestException as exc:
            logger.warning("[sam2-real] 取回产物失败 %s：%s", remote_key, exc)
            return False
        if r.status_code != 200 or not r.content:
            logger.warning("[sam2-real] 取回产物 HTTP %s：%s", r.status_code, remote_key)
            return False
        with open(out_path, "wb") as fp:
            fp.write(r.content)
        return True

    def render_mask_png(self, item: dict, out_path: str) -> str:
        if self._fetch(item.get("mask_key", ""), out_path):
            return out_path
        # 真产物取不到时**不留假图**：画 mask 外接框的实心矩形并写 warning，
        # 前端/下游据此知道这一格没有可信轮廓。
        from PIL import Image, ImageDraw

        b = item["bbox"]
        w, h = max(1, int(b["w"])), max(1, int(b["h"]))
        img = Image.new("L", (w, h), 0)
        ImageDraw.Draw(img).rectangle([0, 0, w - 1, h - 1], fill=255)
        img.save(out_path)
        logger.warning("[sam2-real] 无真 mask 产物（外接框矩形退化）bbox=%s", b)
        return out_path

    def render_rgba_png(self, item: dict, out_path: str) -> str:
        """真 RGBA 图层 = 原图真实像素 × 真 SAM2 mask（服务侧已合成好）。

        这一层必须是真像素 × 真 mask：纯色/白底子图会让真双塔把所有元素向量压成
        同一点（cos≈1），检索整体失效（详见 stub_sam2.render_rgba_png 头注）。
        """
        if self._fetch(item.get("rgba_key", ""), out_path):
            return out_path
        raise VisionServiceError(
            f"SAM2 没给出 rgba 产物（rgba_key={item.get('rgba_key')!r}）—— "
            "真像素缺失时不回退纯色：宁可这一格显式失败，"
            "也不能让白块向量混进向量库污染相似度")


def make_detector(base: str, **kw) -> HttpGroundingDINO:
    return HttpGroundingDINO(base=base, **kw)


def make_segmenter(base: str, **kw) -> HttpSAM2:
    return HttpSAM2(base=base, **kw)


__all__ = ["HttpGroundingDINO", "HttpSAM2", "VisionServiceError",
           "phrase_to_category", "make_detector", "make_segmenter"]
