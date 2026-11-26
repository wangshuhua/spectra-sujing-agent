"""LLM 推理网关（OpenAI 兼容）+ VLM 三处用途（§3.4）。

纪律：
- 用**实名模型**（qwen3-32b），不要用 `fast` 这类不透明别名 —— 否则无法做质量对比与归因。
- VLM 只在三处，且**都不在关键路径**：① 元素中文语义描述 ② 商标/水印判定依据 ③ 证据链自然语言归因。
- 网关不通 → 直接砍掉这三处，主链路零影响（这是**设计出来的降级**，不是事故降级）。
  因此 `LLM_ENABLED=false`（dev 默认）时返回 stub 文本，不抛异常。
"""
from __future__ import annotations

import logging
from typing import Optional

from config import LLM_API_BASE, LLM_API_KEY, LLM_ENABLED, LLM_MODEL, LLM_TIMEOUT, VLM_MODEL

logger = logging.getLogger(__name__)


class LlmGateway:
    def __init__(self) -> None:
        self.enabled = bool(LLM_ENABLED and LLM_API_KEY and LLM_API_BASE)
        if not self.enabled:
            logger.info("LLM 网关未启用（LLM_ENABLED/KEY 未配）→ 语义层走 stub，主链路不受影响")

    def chat(self, prompt: str, system: str = "", model: Optional[str] = None,
             max_tokens: int = 1024, temperature: float = 0.2) -> str:
        if not self.enabled:
            return self._stub(prompt)
        try:
            import httpx

            messages = ([{"role": "system", "content": system}] if system else []) + \
                       [{"role": "user", "content": prompt}]
            resp = httpx.post(
                f"{LLM_API_BASE}/chat/completions",
                headers={"Authorization": f"Bearer {LLM_API_KEY}", "Content-Type": "application/json"},
                json={"model": model or LLM_MODEL, "messages": messages,
                      "max_tokens": max_tokens, "temperature": temperature},
                timeout=LLM_TIMEOUT,
            )
            resp.raise_for_status()
            data = resp.json()
            return data["choices"][0]["message"]["content"]
        except Exception as exc:
            logger.warning("LLM 网关调用失败(%s) → 该语义层能力降级为 stub（V7/R9）", exc)
            return self._stub(prompt)

    def describe_element(self, category: str, ocr_text: str, brand: str) -> str:
        """VLM 用途①：给元素出中文语义描述（喂 Chinese-CLIP 文本侧 / query 改写）。"""
        prompt = (
            f"用一句中文描述这个广告图元素。类别={category}；图上文字={ocr_text or '无'}；"
            f"识别品牌={brand or '未识别'}。只输出描述本身。"
        )
        if not self.enabled:
            parts = [category]
            if brand:
                parts.append(f"含 {brand} 商标")
            if ocr_text:
                parts.append(f"文字「{ocr_text}」")
            return "，".join(parts)
        return self.chat(prompt, model=VLM_MODEL)

    def rationale(self, category: str, sim: float, geo: float, matches: int,
                  domain_type: str, watermark: str) -> str:
        """VLM/LLM 用途②③：判定依据 + 证据链自然语言归因（给法务读的那段）。

        ★ 措辞纪律：只陈述**证据事实**，不下法律结论（免责条款常驻，§L5）。
        """
        facts = (
            f"元素类别={category}；检索相似度={sim:.3f}；几何一致率={geo:.3f}；"
            f"局部特征匹配对数={matches}；来源域类型={domain_type}；水印命中={watermark or '无'}。"
        )
        if not self.enabled:
            bits = [f"该元素与来源素材的检索相似度 {sim:.2f}"]
            if matches:
                bits.append(f"局部特征匹配 {matches} 对、几何一致率 {geo:.2f}")
            if watermark:
                bits.append(f"图上残留水印编号 {watermark}")
            bits.append("提示存在同源可能。以上为技术证据，不构成法律意见，是否侵权以权利人主张与法务判断为准。")
            return "；".join(bits)
        prompt = (
            "你是素材版权合规助手。基于下列**技术证据**写 2~3 句给法务看的判定依据。"
            "要求：只陈述证据事实与不确定性，**不得断言侵权**，末尾提示需人工确认。\n" + facts
        )
        return self.chat(prompt, system="严谨、克制、不下法律结论。")

    @staticmethod
    def _stub(prompt: str) -> str:
        return f"[stub-llm] 未启用网关，占位响应（prompt {len(prompt)} 字）"

    def status(self) -> dict:
        return {"enabled": self.enabled, "base": LLM_API_BASE, "model": LLM_MODEL, "vlm": VLM_MODEL}


_gateway: Optional[LlmGateway] = None


def llm_gateway() -> LlmGateway:
    global _gateway
    if _gateway is None:
        _gateway = LlmGateway()
    return _gateway
