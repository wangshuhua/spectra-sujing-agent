"""Grounding DINO 1.5 —— 开放词汇检测（伪代码替代，不下载权重）。

真实实现要点（接权重时照此替换，见 core/models/README.md）：
    from groundingdino.util.inference import load_model, predict
    model = load_model(CONFIG, CKPT, device=DEVICE)
    boxes, logits, phrases = predict(model, image, prompt_text, box_threshold=0.3, text_threshold=0.25)
    # 输出 xyxy 绝对坐标 → 转 {x,y,w,h}

伪代码语义（保证冒烟链路"看起来像真跑过"）：
- 按 prompt 列表在图上**划出不重叠的候选框**，命中 prompt 词表里的类别才产出；
- 框尺寸按 prompt 的语义优先级分配（背景图占大面积、水印/标识占小面积），
  与真实合成图的尺寸分布一致 → 下游 crop_ratio 过滤、面积排序才有意义。
"""
from __future__ import annotations

import logging
from typing import Dict, List, Sequence

from config import MODELS_STUB
from core.models.base import fingerprint, pseudo_vector

logger = logging.getLogger(__name__)

# prompt 关键词 → (归一化面积区间, 置信度基准, 归入类别)
_PROMPT_SHAPE: Dict[str, tuple] = {
    "background":  ((0.55, 0.95), 0.72, "背景图"),
    "背景":        ((0.55, 0.95), 0.72, "背景图"),
    "person":      ((0.08, 0.35), 0.81, "人物"),
    "人物":        ((0.08, 0.35), 0.81, "人物"),
    "product":     ((0.05, 0.25), 0.76, "商品"),
    "商品":        ((0.05, 0.25), 0.76, "商品"),
    "logo":        ((0.004, 0.03), 0.69, "标识"),
    "trademark":   ((0.004, 0.03), 0.69, "标识"),
    "标识":        ((0.004, 0.03), 0.69, "标识"),
    "watermark":   ((0.002, 0.02), 0.63, "水印文字"),
    "水印":        ((0.002, 0.02), 0.63, "水印文字"),
}


class StubGroundingDINO:
    """伪开放词汇检测器。"""

    name = "grounding_dino_1_5(stub)"

    def __init__(self, box_threshold: float = 0.30):
        self.box_threshold = box_threshold
        if not MODELS_STUB:
            logger.warning("MODELS_STUB=false 但仍在用 StubGroundingDINO —— 请接入真实权重")

    def detect(self, image_path: str, prompts: Sequence[str], width: int = 1200, height: int = 800) -> List[dict]:
        """返回 [{bbox:{x,y,w,h}, conf, label, category, phrase}]，按 conf 降序。"""
        out: List[dict] = []
        cursor_y = 0.02
        for idx, prompt in enumerate(prompts):
            key = self._match_key(prompt)
            if key is None:
                continue
            (area_lo, area_hi), conf_base, category = _PROMPT_SHAPE[key]
            fp = fingerprint("gdino", image_path, prompt, idx)
            ratio = area_lo + (area_hi - area_lo) * (int(fp[:4], 16) / 0xFFFF)
            w_frac = min(0.98, ratio ** 0.5)
            h_frac = min(0.98, ratio / max(w_frac, 1e-6))
            # 确定性抖动，避免所有框完全对齐成网格
            wob = (int(fp[4:6], 16) / 255.0 - 0.5) * 0.06
            x = max(0.0, 0.03 + wob) * width
            y = max(0.0, cursor_y + abs(wob)) * height
            w = w_frac * width
            h = min(h_frac * height, (1.0 - cursor_y - 0.02) * height)
            cursor_y = min(0.85, cursor_y + h_frac * 0.55)
            conf = round(min(0.99, conf_base + (int(fp[6:8], 16) / 255.0 - 0.5) * 0.14), 4)
            if conf < self.box_threshold:
                continue
            out.append({
                "bbox": {"x": round(x, 2), "y": round(y, 2), "w": round(w, 2), "h": round(h, 2)},
                "conf": conf,
                "label": prompt,
                "category": category,
                "phrase": prompt,
                "source_path": "text" if category != "水印文字" else "text",
                "detector": self.name,
            })
        out.sort(key=lambda d: d["conf"], reverse=True)
        logger.debug("[stub-dino] %s prompts=%d → %d boxes", image_path, len(prompts), len(out))
        return out

    @staticmethod
    def _match_key(prompt: str):
        low = prompt.lower()
        for key in _PROMPT_SHAPE:
            if key in low:
                return key
        return None


# 供下游取用：默认检测 prompt 闭集（与五类元素一一对应）
DEFAULT_PROMPTS = (
    "background scene . person . product object . brand logo trademark . watermark text overlay"
)
