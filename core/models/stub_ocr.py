"""PaddleOCR PP-OCRv5 —— OCR + 水印文字（伪代码替代）。

真实实现：`PaddleOCR(use_angle_cls=True, lang='ch', show_log=False)`；
CPU 兜底 RapidOCR（纯 onnx）；印章/竖排 PaddleOCR-VL；亦可复用现网 RAGFlow DeepDoc OCR。

伪代码语义：**水印编号必须可被词账精确检索**（§6 词账专攻"型号/编号"），
所以这里生成结构化、格式稳定的编号串（GETTY-xxxx / VISUAL-xxxx），
而不是随机中文——否则下游"水印命中 → 第三方证据"这条链路无法验证。
"""
from __future__ import annotations

import logging
from typing import Dict, List

from config import MODELS_STUB
from core.models.base import fingerprint

logger = logging.getLogger(__name__)

_STOCK_PREFIX = ("GETTY", "SHUTTERSTOCK", "VISUALCN", "ADOBESTOCK")

# 常见版权图库域名 → 是否版权图库（domain_classify 的伪代码真值表）
COPYRIGHT_DOMAINS = ("gettyimages", "shutterstock", "visualchina", "adobe stock", "stock.adobe", "istock")
SOCIAL_DOMAINS = ("weibo", "xiaohongshu", "douyin", "wechat", "zcool", "behance", "pinterest")
NEWS_DOMAINS = ("news", "xinhua", "people.cn", "thepaper", "reuters", "apnews")


class StubPaddleOCR:
    name = "ppocr_v5(stub)"

    def __init__(self, lang: str = "ch"):
        self.lang = lang
        if not MODELS_STUB:
            logger.warning("MODELS_STUB=false 但仍在用 StubPaddleOCR —— 请接入真实权重")

    def read(self, image_path: str, width: int = 1200, height: int = 800) -> List[dict]:
        """返回 [{text, bbox, conf, is_watermark, watermark_no}]。

        只产出**一条水印 + 一条角标文字**：与合成广告图的常见版式一致，
        也让元素数量可控（示例素材 5 元素 × 4 库 = 20 次比对的口径来源）。
        """
        fp = fingerprint("ocr", image_path)
        prefix = _STOCK_PREFIX[int(fp[:2], 16) % len(_STOCK_PREFIX)]
        serial = str(1000000 + (int(fp[2:8], 16) % 8999999))
        watermark_no = f"{prefix}-{serial}"
        return [
            {
                "text": watermark_no,
                "bbox": {"x": width * 0.06, "y": height * 0.88, "w": width * 0.30, "h": height * 0.05},
                "conf": 0.94,
                "is_watermark": True,
                "watermark_no": watermark_no,
                "source_path": "ocr",
                "category": "水印文字",
                "ocr": self.name,
            },
            {
                "text": f"{prefix} / RF#{serial[:4]}",
                "bbox": {"x": width * 0.68, "y": height * 0.04, "w": width * 0.28, "h": height * 0.04},
                "conf": 0.88,
                "is_watermark": False,
                "watermark_no": "",
                "source_path": "ocr",
                "category": "标识",
                "ocr": self.name,
            },
        ]


def classify_domain(url: str) -> Dict[str, object]:
    """域名归类（§6 域名支路）：版权图库 | 社媒 | 新闻 | 其他。

    ⚠️ R1：Getty/Shutterstock/视觉中国**均无程序化反查接口**（现网实测 403/TLS 失败），
    所以本函数只服务"种子池命中后的归类"，不承担外部反查。
    """
    low = (url or "").lower()
    if not low:
        return {"domain": "", "domain_type": "other", "is_copyright_stock": False}
    host = low.split("//")[-1].split("/")[0]
    if any(k in low for k in COPYRIGHT_DOMAINS):
        dtype, stock = "copyright_stock", True
    elif any(k in low for k in SOCIAL_DOMAINS):
        dtype, stock = "social", False
    elif any(k in low for k in NEWS_DOMAINS):
        dtype, stock = "news", False
    else:
        dtype, stock = "other", False
    return {"domain": host, "domain_type": dtype, "is_copyright_stock": stock}
