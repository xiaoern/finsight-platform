"""技能处理器：将公司名/别名解析为 A 股 6 位代码（内置常见别名表 + 规则）。"""
from __future__ import annotations

import re
from typing import Any, Optional

_CN_STOCK_ALIAS: dict[str, str] = {
    "贵州茅台": "600519",
    "茅台": "600519",
    "工商银行": "601398",
    "工行": "601398",
    "建设银行": "601939",
    "建行": "601939",
    "比亚迪": "002594",
    "宁德时代": "300750",
    "中国平安": "601318",
    "招商银行": "600036",
}


def _extract_6digit_code(text: str) -> Optional[str]:
    if not text:
        return None
    m = re.search(r"(\d{6})", str(text))
    return m.group(1) if m else None


def _resolve_a_share_code_from_text(text: str) -> Optional[str]:
    t = (text or "").strip()
    if not t:
        return None
    c = _extract_6digit_code(t)
    if c:
        return c
    for key in sorted(_CN_STOCK_ALIAS.keys(), key=len, reverse=True):
        if key in t:
            return _CN_STOCK_ALIAS[key]
    return None


async def execute(**kwargs: Any) -> Optional[str]:
    text = str(kwargs.get("text") or "").strip()
    return _resolve_a_share_code_from_text(text)

