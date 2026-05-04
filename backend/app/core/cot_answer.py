"""思维链输出解析：从带 <thinking>/<answer> 的模型原文中提取最终答案，供对话展示与 RAG 评估。"""
from __future__ import annotations

import re


def extract_answer_from_cot(text: str) -> str:
    """
    优先取 <answer>...</answer> 内正文；若无该标签则去掉 <thinking> 块后余下全文；
    仍为空则返回去首尾空白的原文。
    """
    raw = (text or "").strip()
    if not raw:
        return ""

    m = re.search(r"<answer>\s*(.*?)\s*</answer>", raw, re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip()

    stripped = re.sub(
        r"<thinking>\s*[\s\S]*?\s*</thinking>",
        "",
        raw,
        flags=re.IGNORECASE,
    ).strip()
    return stripped if stripped else raw
