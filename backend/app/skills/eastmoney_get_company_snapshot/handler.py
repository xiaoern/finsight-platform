"""技能处理器：东方财富接口拉取 A 股公司概况快照（6 位代码）。"""
from __future__ import annotations

import json
import re
from typing import Any

import httpx
import asyncio


async def execute(**kwargs: Any) -> str:
    code_6 = str(kwargs.get("code_6") or "").strip()
    if not re.fullmatch(r"\d{6}", code_6):
        raise ValueError("code_6 必须为 6 位数字")

    mc = 1 if code_6.startswith("6") else 0
    url = "https://push2.eastmoney.com/api/qt/stock/get"
    params = {
        "secid": f"{mc}.{code_6}",
        "invt": "2",
        "fltt": "2",
        "fields": (
            "f57,f58,f43,f44,f45,f46,f47,f48,f49,f84,f85,"
            "f116,f117,f162,f167,f168,f169,f170,f173,f177"
        ),
    }
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
        "Referer": "https://quote.eastmoney.com/",
    }

    last_err: str | None = None
    d: dict = {}
    for attempt in range(4):
        try:
            async with httpx.AsyncClient(timeout=20.0, trust_env=False, headers=headers) as client:
                r = await client.get(url, params=params)
                r.raise_for_status()
                d = (r.json() or {}).get("data") or {}
            break
        except Exception as e:
            last_err = str(e)
            await asyncio.sleep(0.25 + (attempt**2) * 0.45)

    if not d:
        return json.dumps(
            {
                "status": "error",
                "message": "eastmoney 返回空数据或多次断连",
                "code": code_6,
                "error": last_err or "unknown",
            },
            ensure_ascii=False,
        )

    summary: dict[str, Any] = {
        "代码": code_6,
        "数据来源": "eastmoney_direct_httpx_async",
        "f57_代码展示": d.get("f57"),
        "f58_名称": d.get("f58"),
        "f43_最新价相关": d.get("f43"),
        "f44_最高": d.get("f44"),
        "f45_最低": d.get("f45"),
        "f46_今开": d.get("f46"),
        "f47_昨收": d.get("f47"),
        "f116_总市值": d.get("f116"),
        "f117_流通市值": d.get("f117"),
        "f162_市盈率动": d.get("f162"),
        "f167_市净率": d.get("f167"),
        "f168_涨幅相关": d.get("f168"),
        "f169_涨跌额相关": d.get("f169"),
        "f170_振幅相关": d.get("f170"),
    }
    return json.dumps(summary, ensure_ascii=False, default=str)

