"""技能处理器：按股票代码拉取基本面数据（委托 app.tools.market.get_stock_fundamentals）。"""
from __future__ import annotations

import asyncio
import json
from typing import Any


async def execute(**kwargs: Any) -> str:
    ticker = str(kwargs.get("ticker") or "").strip()
    try:
        from app.tools.market import get_stock_fundamentals  # noqa: WPS433

        return await asyncio.to_thread(get_stock_fundamentals.invoke, {"ticker": ticker})
    except Exception as e:
        return json.dumps(
            {
                "status": "error",
                "tool": "get_stock_fundamentals",
                "ticker": ticker,
                "error": str(e),
            },
            ensure_ascii=False,
        )

