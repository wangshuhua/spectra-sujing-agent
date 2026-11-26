"""PeopleSerif —— 人体/肖像定位（伪代码替代）。

真实实现：PeopleSerif（CPU 可跑）/ YOLOX 人体；备选 MediaPipe Pose、RetinaFace。
★ 合规红线：**只做人体部位定位，绝不做人脸识别/身份识别**（赛题与个保法双约束）。

伪代码语义：给一个人物 bbox，派生头/躯干/四肢的相对位置（比例来自成人解剖近似），
供"人物元素可进一步按部位拆分图层"的演示，不产出任何身份特征。
"""
from __future__ import annotations

import logging
from typing import Dict, List

from config import MODELS_STUB

logger = logging.getLogger(__name__)

# (部位, y 起点比例, y 终点比例, x 起点比例, x 终点比例) —— 成人比例近似
_PARTS = (
    ("head", 0.00, 0.16, 0.34, 0.66),
    ("torso", 0.16, 0.55, 0.24, 0.76),
    ("left_arm", 0.18, 0.52, 0.02, 0.26),
    ("right_arm", 0.18, 0.52, 0.74, 0.98),
    ("legs", 0.55, 1.00, 0.28, 0.72),
)


class StubPeopleSerif:
    name = "peopleserif(stub)"

    def __init__(self) -> None:
        if not MODELS_STUB:
            logger.warning("MODELS_STUB=false 但仍在用 StubPeopleSerif —— 请接入真实权重")

    def parse(self, image_path: str, person_bbox: Dict[str, float]) -> List[dict]:
        out: List[dict] = []
        x, y, w, h = person_bbox["x"], person_bbox["y"], person_bbox["w"], person_bbox["h"]
        for part, y0, y1, x0, x1 in _PARTS:
            out.append({
                "part": part,
                "bbox": {
                    "x": round(x + x0 * w, 2), "y": round(y + y0 * h, 2),
                    "w": round((x1 - x0) * w, 2), "h": round((y1 - y0) * h, 2),
                },
                "conf": 0.83,
                "category": "人物",
                "source_path": "body",
                "identifier": "none(隐私合规：不做身份识别)",
                "parser": self.name,
            })
        return out
