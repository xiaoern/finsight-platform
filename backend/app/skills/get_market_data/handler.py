"""技能处理器：按股票代码拉取行情数据（委托 app.tools.market.get_market_data）。"""
from __future__ import annotations

import asyncio
import json
from typing import Any


async def execute(**kwargs: Any) -> str:
    ticker = str(kwargs.get("ticker") or "").strip()
    try:
        # app.tools.market.get_market_data 是 LangChain Tool 对象，避免当普通函数调用
        from app.tools.market import get_market_data  # noqa: WPS433

        return await asyncio.to_thread(get_market_data.invoke, {"ticker": ticker})
    except Exception as e:
        return json.dumps(
            {"status": "error", "tool": "get_market_data", "ticker": ticker, "error": str(e)},
            ensure_ascii=False,
        )

