"""技能处理器：东方财富接口拉取 A 股日 K 线（6 位代码与可选天数）。"""
from __future__ import annotations

import json
import re
from datetime import datetime, timedelta
from typing import Any

import httpx
import asyncio


async def execute(**kwargs: Any) -> str:
    code_6 = str(kwargs.get("code_6") or "").strip()
    days = int(kwargs.get("days") or 60)
    if not re.fullmatch(r"\d{6}", code_6):
        raise ValueError("code_6 必须为 6 位数字")
    if days < 1:
        days = 1
    if days > 200:
        days = 200

    mc = 1 if code_6.startswith("6") else 0
    end = datetime.now().strftime("%Y%m%d")
    start = (datetime.now() - timedelta(days=max(400, int(days) * 8))).strftime("%Y%m%d")

    url = "https://push2his.eastmoney.com/api/qt/stock/kline/get"
    params = {
        "fields1": "f1,f2,f3,f4,f5,f6",
        "fields2": "f51,f52,f53,f54,f55,f56,f57,f58,f59,f60,f61,f116",
        "ut": "7eea3edcaed734bea9cbfc24409ed989",
        "klt": "101",
        "fqt": "0",
        "secid": f"{mc}.{code_6}",
        "beg": start,
        "end": end,
    }
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
        "Referer": "https://quote.eastmoney.com/",
    }

    # 自动重试 + 退避：东财偶发断连较常见（Server disconnected...）
    last_err: str | None = None
    data = None
    for attempt in range(4):
        try:
            async with httpx.AsyncClient(timeout=25.0, trust_env=False, headers=headers) as client:
                r = await client.get(url, params=params)
                r.raise_for_status()
                data = r.json()
            break
        except Exception as e:
            last_err = str(e)
            # 0.3s / 0.8s / 1.8s / 3.2s
            await asyncio.sleep(0.3 + (attempt**2) * 0.5)

    # 兜底：若东财多次失败，尝试搜狐 hisHq（JSONP）
    if data is None:
        sohu = await _fetch_sohu_hist(code_6, int(days))
        if sohu is not None:
            return sohu
        return json.dumps(
            {
                "status": "error",
                "source": "eastmoney_get_daily_kline",
                "code_6": code_6,
                "message": "东财接口多次断连且搜狐兜底失败",
                "error": last_err or "unknown",
            },
            ensure_ascii=False,
        )

    klines = (data.get("data") or {}).get("klines") or []
    if not klines:
        return "[]"

    klines = klines[-int(days) :]
    out: list[dict[str, Any]] = []
    for line in klines:
        parts = str(line).split(",")
        if len(parts) < 6:
            continue
        try:
            out.append(
                {
                    "date": parts[0],
                    "open": float(parts[1]),
                    "close": float(parts[2]),
                    "high": float(parts[3]),
                    "low": float(parts[4]),
                    "volume": float(parts[5]),
                }
            )
        except (TypeError, ValueError, IndexError):
            continue
    return json.dumps(out, ensure_ascii=False)


async def _fetch_sohu_hist(code_6: str, days: int) -> str | None:
    """
    搜狐 hisHq JSONP 兜底：输出项目统一 OHLCV JSON list。
    """
    prefix = "sh" if code_6.startswith("6") else "cn"
    sohu_code = f"{prefix}_{code_6}"
    url = (
        "https://q.stock.sohu.com/hisHq"
        f"?code={sohu_code}&stat=1&order=D&period=d"
        "&callback=historySearchHandler&rt=jsonp"
    )
    headers = {"User-Agent": "Mozilla/5.0", "Accept": "text/html,application/json,*/*"}
    try:
        async with httpx.AsyncClient(timeout=15.0, trust_env=False, headers=headers) as client:
            resp = await client.get(url)
            text = resp.text
        # JSONP: historySearchHandler([...])
        m = re.search(r"historySearchHandler\((.*)\)\s*;?", text, re.DOTALL)
        if not m:
            return None
        payload = json.loads(m.group(1))
        hq = payload[0].get("hq", [])
        if not hq:
            return None
        rows = list(reversed(hq[: max(1, min(200, int(days)))]))
        out = []
        for r in rows:
            date = r[0]
            open_ = float(r[1]) if r[1] not in (None, "") else None
            close_ = float(r[2]) if r[2] not in (None, "") else None
            low_ = float(r[5]) if r[5] not in (None, "") else None
            high_ = float(r[6]) if r[6] not in (None, "") else None
            volume_ = float(r[7]) if r[7] not in (None, "") else None
            if close_ is None:
                continue
            out.append(
                {
                    "date": date,
                    "open": open_,
                    "close": close_,
                    "high": high_,
                    "low": low_,
                    "volume": volume_,
                }
            )
        if not out:
            return None
        return json.dumps(out, ensure_ascii=False)
    except Exception:
        return None

