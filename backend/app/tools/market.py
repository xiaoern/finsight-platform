"""行情与基本面工具：A 股/美股行情、新闻、股票解析等，供 Agent 通过 LangChain tool 调用。"""
import yfinance as yf
import pandas as pd
import json
import httpx
import re
import time
from datetime import datetime, timedelta
from typing import Optional
from langchain.tools import tool
from flashrank import Ranker, RerankRequest
from app.core.config import settings

# ==================== 性能关键点 ====================
# 在模块层级初始化 Ranker，避免每次调用都重新加载模型
# 使用轻量级模型 ms-marco-TinyBERT-L-2-v2 以提升速度
ranker = Ranker(model_name="ms-marco-TinyBERT-L-2-v2")
# ===================================================

# 数据策略：A 股一律「东财/AKShare 等国内源优先」；仅国内源失败或未识别为 A 股时再走 yfinance/搜狐/NewsAPI 等。

# 沪深 A 股「代码-简称」表缓存（用于「比亚迪」→ 002594），约 10s 级冷启动，默认 12h 刷新
_CODE_NAME_DF_CACHE: Optional[pd.DataFrame] = None
_CODE_NAME_CACHE_TS: float = 0.0
_CODE_NAME_TTL_SEC = 12 * 3600

# 常见口语 → 代码（表中亦有，此处作兜底与加速）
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


def format_ticker(ticker: str) -> str:
    """内部函数：清理并标准化 A 股代码后缀，防止 002594.SZ.SZ 错误"""
    # 1. 提取纯数字部分
    clean_ticker = ticker.split('.')[0]
    # 2. 根据 A 股规则补全后缀
    if clean_ticker.startswith('6'):
        return f"{clean_ticker}.SS"
    return f"{clean_ticker}.SZ"


def _extract_6digit_code(ticker: str) -> Optional[str]:
    """
    从各种可能的入参中提取 6 位 A 股代码数字部分。
    例如: '002594.SZ' / '002594' / 'cn_002594' 都会得到 '002594'
    """
    if not ticker:
        return None
    m = re.search(r"(\d{6})", str(ticker))
    return m.group(1) if m else None


def _get_a_share_code_name_table() -> Optional[pd.DataFrame]:
    global _CODE_NAME_DF_CACHE, _CODE_NAME_CACHE_TS
    now = time.time()
    if _CODE_NAME_DF_CACHE is not None and (now - _CODE_NAME_CACHE_TS) < _CODE_NAME_TTL_SEC:
        return _CODE_NAME_DF_CACHE
    try:
        import akshare as ak

        df = ak.stock_info_a_code_name()
        if df is None or df.empty:
            return None
        _CODE_NAME_DF_CACHE = df
        _CODE_NAME_CACHE_TS = now
        print(f"--- [Tool] 已缓存沪深 A 股代码表 {len(df)} 条（中文名→代码，TTL {_CODE_NAME_TTL_SEC // 3600}h）---")
        return df
    except Exception as e:
        print(f"--- [Tool Warning] 加载沪深 A 股代码表失败: {e} ---")
        return None


def _resolve_cn_stock_name_to_code(user_text: str) -> Optional[str]:
    """
    在用户句子中匹配 A 股简称（name 列）：取「出现在句中的最长简称」，减少「银行」等过短误匹配。
    """
    t = (user_text or "").strip()
    if len(t) < 2:
        return None
    # 别名（按长度长的优先）
    for key in sorted(_CN_STOCK_ALIAS.keys(), key=len, reverse=True):
        if key in t:
            c = _CN_STOCK_ALIAS[key]
            print(f"--- [Tool] 别名匹配: 「{key}」 → {c} ---")
            return c
    df = _get_a_share_code_name_table()
    if df is None or df.empty:
        return None
    col_code = "code" if "code" in df.columns else df.columns[0]
    col_name = "name" if "name" in df.columns else df.columns[1]
    try:
        exact = df[df[col_name].astype(str).str.strip() == t]
        if len(exact) == 1:
            c = str(exact.iloc[0][col_code]).zfill(6)
            print(f"--- [Tool] 简称全匹配 → {c} ---")
            return c
    except Exception:
        pass
    best_code: Optional[str] = None
    best_len = 0
    min_len = 2
    try:
        for _, row in df.iterrows():
            name = str(row[col_name]).strip()
            if len(name) < min_len or name.lower() == "nan":
                continue
            if name in t and len(name) > best_len:
                best_len = len(name)
                best_code = str(row[col_code]).zfill(6)
    except Exception:
        return best_code
    if best_code:
        print(f"--- [Tool] 中文简称最长匹配（{best_len} 字）→ {best_code} ---")
    return best_code


def resolve_user_text_to_a_share_code(text: str) -> Optional[str]:
    """
    解析用户或模型传入的标的字符串为 6 位 A 股代码：
    1) 文本中的 6 位数字优先；
    2) 否则用沪深 A 股简称表 + 别名（如「比亚迪」→ 002594）。
    非 A 股或未匹配时返回 None。
    """
    if not text or not str(text).strip():
        return None
    s = str(text).strip()
    c = _extract_6digit_code(s)
    if c:
        return c
    return _resolve_cn_stock_name_to_code(s)


def _fetch_hist_eastmoney_direct(code_6: str, days: int = 20) -> Optional[str]:
    """
    东方财富日 K 直连（httpx + trust_env=False），绕过系统代理/坏 VPN 导致 akshare requests 全失败。
    """
    mc = 1 if code_6.startswith("6") else 0
    end = datetime.now().strftime("%Y%m%d")
    start = (datetime.now() - timedelta(days=max(400, days * 8))).strftime("%Y%m%d")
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
    try:
        with httpx.Client(timeout=25.0, trust_env=False, headers=headers) as client:
            r = client.get(url, params=params)
        r.raise_for_status()
        data = r.json()
        kl = (data.get("data") or {}).get("klines") or []
        if not kl:
            return None
        kl = kl[-days:]
        out = []
        for line in kl:
            parts = line.split(",")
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
        if not out:
            return None
        print(f"--- [Tool] 东财直连日K OK {code_6}，{len(out)} 条（trust_env=False）---")
        return json.dumps(out, ensure_ascii=False)
    except Exception as ex:
        print(f"--- [Tool Warning] 东财直连日K失败 {code_6}: {ex} ---")
        return None


def _fetch_market_hist_akshare(code_6: str, days: int = 20) -> Optional[str]:
    """A 股日 K：AKShare 封装（内部仍走 requests，易被代理干扰）。"""
    try:
        import akshare as ak

        end = datetime.now().strftime("%Y%m%d")
        start = (datetime.now() - timedelta(days=max(365, days * 6))).strftime("%Y%m%d")
        df = ak.stock_zh_a_hist(
            symbol=code_6, period="daily", start_date=start, end_date=end, adjust=""
        )
        if df is None or df.empty:
            return None
        df2 = df.tail(days)
        out = []
        for _, row in df2.iterrows():
            try:
                out.append(
                    {
                        "date": str(row.iloc[0]),
                        "open": float(row.iloc[2]),
                        "close": float(row.iloc[3]),
                        "high": float(row.iloc[4]),
                        "low": float(row.iloc[5]),
                        "volume": float(row.iloc[6]),
                    }
                )
            except (TypeError, ValueError, IndexError):
                continue
        if not out:
            return None
        print(f"--- [Tool] AKShare 日线 OK {code_6}，{len(out)} 条 ---")
        return json.dumps(out, ensure_ascii=False)
    except Exception as ex:
        print(f"--- [Tool Warning] AKShare 日线失败 {code_6}: {ex} ---")
        return None


def _fetch_fundamentals_eastmoney_direct(code_6: str) -> Optional[str]:
    """东财个股快照（httpx 直连，trust_env=False）。"""
    mc = 1 if code_6.startswith("6") else 0
    url = "https://push2.eastmoney.com/api/qt/stock/get"
    params = {
        "secid": f"{mc}.{code_6}",
        "invt": "2",
        "fltt": "2",
        "fields": "f57,f58,f43,f44,f45,f46,f47,f48,f49,f84,f85,f116,f117,f162,f167,f168,f169,f170,f173,f177",
    }
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
        "Referer": "https://quote.eastmoney.com/",
    }
    try:
        with httpx.Client(timeout=20.0, trust_env=False, headers=headers) as client:
            r = client.get(url, params=params)
        r.raise_for_status()
        d = r.json().get("data") or {}
        if not d:
            return None
        summary = {
            "代码": code_6,
            "数据来源": "eastmoney_direct_httpx",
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
        print(f"--- [Tool] 东财直连简况 OK {code_6} ---")
        return json.dumps(summary, ensure_ascii=False, default=str)
    except Exception as ex:
        print(f"--- [Tool Warning] 东财直连简况失败 {code_6}: {ex} ---")
        return None


def _fetch_fundamentals_akshare(code_6: str) -> Optional[str]:
    """A 股简况：AKShare stock_individual_info_em（东方财富，无需密钥）。"""
    try:
        import akshare as ak

        df = ak.stock_individual_info_em(symbol=code_6)
        if df is None or df.empty:
            return None
        summary: dict = {"代码": code_6, "数据来源": "akshare_em_个股信息"}
        for _, row in df.iterrows():
            k, v = row.iloc[0], row.iloc[1]
            summary[str(k)] = v if pd.notna(v) else None
        print(f"--- [Tool] AKShare 个股信息 OK {code_6} ---")
        return json.dumps(summary, ensure_ascii=False, default=str)
    except Exception as ex:
        print(f"--- [Tool Warning] AKShare 基本面失败 {code_6}: {ex} ---")
        return None


def _parse_jsonp_body(text: str) -> dict:
    i = text.find("(")
    j = text.rfind(")")
    if i < 0 or j <= i:
        raise ValueError("invalid jsonp")
    return json.loads(text[i + 1 : j])


def _em_clean_snippet(s: str) -> str:
    if not s:
        return ""
    t = str(s).replace("<em>", "").replace("</em>", "")
    t = t.replace("\u3000", "").replace("\r\n", " ").replace("\n", " ")
    return t.strip()


def _fetch_news_cn_eastmoney(keyword: str, query: Optional[str]) -> Optional[str]:
    """
    东方财富搜索 API（JSONP），个股相关资讯。
    自实现清洗逻辑，避免 akshare stock_news_em 在 PyArrow 字符串列上的正则兼容问题。
    """
    try:
        inner_param = {
            "uid": "",
            "keyword": keyword,
            "type": ["cmsArticleWebOld"],
            "client": "web",
            "clientType": "web",
            "clientVersion": "curr",
            "param": {
                "cmsArticleWebOld": {
                    "searchScope": "default",
                    "sort": "default",
                    "pageIndex": 1,
                    "pageSize": 20,
                    "preTag": "<em>",
                    "postTag": "</em>",
                }
            },
        }
        cb = "jQuery_finance_cb"
        params = {
            "cb": cb,
            "param": json.dumps(inner_param, ensure_ascii=False),
            "_": "0",
        }
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
            "Referer": "https://so.eastmoney.com/",
        }
        with httpx.Client(timeout=18.0) as client:
            r = client.get(
                "https://search-api-web.eastmoney.com/search/jsonp",
                params=params,
                headers=headers,
            )
        if r.status_code != 200:
            return None
        data = _parse_jsonp_body(r.text)
        items = data.get("result", {}).get("cmsArticleWebOld") or []
        news_list = []
        for a in items:
            title = _em_clean_snippet(a.get("title", ""))
            pub = str(a.get("mediaName", "") or "")
            link = str(a.get("url") or "")
            if not link and a.get("code"):
                link = "http://finance.eastmoney.com/a/" + str(a.get("code")) + ".html"
            uid = str(a.get("code") or link or title)
            news_list.append(
                {
                    "uuid": uid,
                    "title": title,
                    "publisher": pub,
                    "link": link,
                    "providerPublishTime": 0,
                }
            )
        if not news_list:
            return None
        print(f"--- [Tool] 东财资讯 OK keyword={keyword!r}，{len(news_list)} 条 ---")
        return _rank_and_format_news(news_list, keyword, query, "eastmoney_cn")
    except Exception as ex:
        print(f"--- [Tool Warning] 东财资讯失败: {ex} ---")
        return None


async def _fetch_recent_his_close_from_sohu(code_6: str, days: int = 20) -> Optional[str]:
    """
    从搜狐 `hisHq` 获取最近交易日的 OHLCV，并输出为项目使用的 JSON list。
    输出格式: [{date, open, close, high, low, volume}, ...]（按时间升序）
    """
    # SZ: cn_xxxxxx；SH: sh_xxxxxx（搜狐历史行情的约定）
    prefix = "sh" if code_6.startswith("6") else "cn"
    sohu_code = f"{prefix}_{code_6}"

    url = (
        "https://q.stock.sohu.com/hisHq"
        f"?code={sohu_code}&stat=1&order=D&period=d"
        "&callback=historySearchHandler&rt=jsonp"
    )

    try:
        headers = {
            "User-Agent": "Mozilla/5.0",
            "Accept": "text/html,application/json,*/*",
        }
        async with httpx.AsyncClient(timeout=15, trust_env=False, headers=headers) as client:
            resp = await client.get(url)
            text = resp.text

        # JSONP: historySearchHandler([...])
        m = re.search(r"historySearchHandler\((.*)\)\s*;?", text, re.DOTALL)
        if not m:
            raise ValueError("Sohu hisHq: cannot parse jsonp payload")

        payload = json.loads(m.group(1))
        hq = payload[0].get("hq", [])
        if not hq:
            return None

        # hq 通常是“最新在前”（降序），取最近 days 后再反转成升序
        latest_rows = hq[:days]
        rows = list(reversed(latest_rows))

        out = []
        for r in rows:
            # [date, open, close, change, change_pct, low, high, volume, amount, turnover]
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

        return json.dumps(out, ensure_ascii=False)
    except Exception:
        return None


def _fetch_sohu_hist_sync(code_6: str, days: int = 20) -> Optional[str]:
    """搜狐日 K 同步拉取（trust_env=False，供同步工具 fallback）。"""
    prefix = "sh" if code_6.startswith("6") else "cn"
    sohu_code = f"{prefix}_{code_6}"
    url = (
        "https://q.stock.sohu.com/hisHq"
        f"?code={sohu_code}&stat=1&order=D&period=d"
        "&callback=historySearchHandler&rt=jsonp"
    )
    headers = {
        "User-Agent": "Mozilla/5.0",
        "Accept": "text/html,application/json,*/*",
    }
    try:
        with httpx.Client(timeout=15.0, trust_env=False, headers=headers) as client:
            text = client.get(url).text
        m = re.search(r"historySearchHandler\((.*)\)\s*;?", text, re.DOTALL)
        if not m:
            return None
        payload = json.loads(m.group(1))
        hq = payload[0].get("hq", [])
        if not hq:
            return None
        latest_rows = hq[:days]
        rows = list(reversed(latest_rows))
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
        print(f"--- [Tool] 搜狐日线 sync OK {code_6}，{len(out)} 条（trust_env=False）---")
        return json.dumps(out, ensure_ascii=False)
    except Exception as ex:
        print(f"--- [Tool Warning] 搜狐日线 sync 失败 {code_6}: {ex} ---")
        return None


@tool
def get_market_data(ticker: str):
    """
    获取股票行情数据。支持「比亚迪」「002594」「002594.SZ」等形式。
    A 股：东财直连（绕过坏代理）→ AKShare → yfinance → 搜狐；非 A 股：直接 yfinance。
    """
    code_6 = resolve_user_text_to_a_share_code(ticker)

    if code_6:
        em = _fetch_hist_eastmoney_direct(code_6, 20)
        if em:
            return em
        cn = _fetch_market_hist_akshare(code_6, 20)
        if cn:
            return cn

    try:
        symbol = format_ticker(code_6) if code_6 else str(ticker).strip().upper()
        print(f"--- [Tool] AKShare 无数据或非 A 股，回退 yfinance: {symbol} ---")

        stock = yf.Ticker(symbol)
        # 尝试获取最近 1 个月的数据
        df = stock.history(period="1mo")

        if df.empty:
            raise ValueError("Empty Data")

        df = df.reset_index()
        df["Date"] = df["Date"].dt.strftime("%Y-%m-%d")
        df_result = df[["Date", "Open", "Close", "High", "Low", "Volume"]].tail(20)
        df_result.columns = ["date", "open", "close", "high", "low", "volume"]
        return df_result.to_json(orient="records", force_ascii=False)

    except Exception as e:
        print(f"--- [Tool Warning] yfinance 取数失败: {str(e)} ---")

        if code_6:
            print(f"--- [Tool] A 股尝试搜狐行情 fallback（{code_6}）---")
            sn = _fetch_sohu_hist_sync(code_6, 20)
            if sn:
                print(f"--- [Tool] sohu sync fallback 成功（{code_6}）---")
                return sn
            try:
                import asyncio

                loop = asyncio.get_event_loop()
            except RuntimeError:
                loop = None

            try:
                if loop and loop.is_running():
                    fut = asyncio.run_coroutine_threadsafe(
                        _fetch_recent_his_close_from_sohu(code_6, 20), loop
                    )
                    res = fut.result(timeout=20)
                    if res:
                        print(f"--- [Tool] sohu fallback 成功（{code_6}）---")
                        return res
                else:
                    res = asyncio.run(_fetch_recent_his_close_from_sohu(code_6, 20))
                    if res:
                        print(f"--- [Tool] sohu fallback 成功（{code_6}）---")
                        return res
            except Exception as e2:
                print(f"--- [Tool Warning] sohu fallback 失败: {str(e2)} ---")

        return json.dumps(
            {
                "status": "error",
                "data": [],
                "reason": str(e),
                "ticker": ticker,
                "resolved_a_share": code_6,
            },
            ensure_ascii=False,
        )


@tool
def get_stock_fundamentals(ticker: str):
    """
    获取股票简况。支持中文简称；A 股优先 AKShare（东财），否则 yfinance。
    """
    code_6 = resolve_user_text_to_a_share_code(ticker)
    if code_6:
        em_f = _fetch_fundamentals_eastmoney_direct(code_6)
        if em_f:
            return em_f
        ak_f = _fetch_fundamentals_akshare(code_6)
        if ak_f:
            return ak_f

    try:
        symbol = format_ticker(code_6) if code_6 else str(ticker).strip().upper()
        stock = yf.Ticker(symbol)
        # 使用 fast_info 代替 stock.info，后者请求量过大极易触发 Rate Limit
        info = stock.fast_info
        summary = {
            "当前价格": round(info.last_price, 2) if info.last_price else "N/A",
            "市值": f"{round(info.market_cap / 1e8, 2)}亿" if info.market_cap else "N/A",
            "代码": symbol,
            "数据来源": "yfinance_safety_mode"
        }
        return json.dumps(summary, ensure_ascii=False)
    except Exception:
        return json.dumps({
            "status": "error",
            "data": {},
            "message": "基本面数据暂时离线"
        }, ensure_ascii=False)


@tool
def get_technical_data(ticker: str):
    """
    获取长周期日 K。支持中文简称；A 股优先 AKShare，否则 yfinance。
    """
    code_6 = resolve_user_text_to_a_share_code(ticker)
    if code_6:
        em = _fetch_hist_eastmoney_direct(code_6, 60)
        if em:
            return em
        cn = _fetch_market_hist_akshare(code_6, 60)
        if cn:
            return cn

    try:
        symbol = format_ticker(code_6) if code_6 else str(ticker).strip().upper()
        stock = yf.Ticker(symbol)
        df = stock.history(period="3mo")
        df = df.reset_index()
        df['Date'] = df['Date'].dt.strftime('%Y-%m-%d')
        return df.tail(60).to_json(orient="records", force_ascii=False)
    except Exception:
        return "[]"


@tool
def get_financial_news(ticker: str, query: Optional[str] = None) -> str:
    """
    获取股票相关新闻并语义重排序。
    支持中文简称；A 股优先东财搜索，其次 yfinance -> NewsAPI -> Finnhub。
    """
    code_6 = resolve_user_text_to_a_share_code(ticker)
    if code_6:
        em_kw = f"{code_6} {query}".strip() if query else code_6
        em_news = _fetch_news_cn_eastmoney(em_kw, query)
        if em_news:
            return em_news

    if code_6:
        symbol = format_ticker(code_6)
    elif str(ticker).isdigit() and len(str(ticker)) == 6:
        symbol = format_ticker(ticker)
    else:
        symbol = str(ticker).strip().upper()

    result = _fetch_from_yfinance(symbol, query)
    if result:
        return result
    
    # 尝试数据源 2: NewsAPI
    result = _fetch_from_newsapi(symbol, query)
    if result:
        return result
    
    # 尝试数据源 3: Finnhub
    result = _fetch_from_finnhub(symbol, query)
    if result:
        return result
    
    # 所有数据源都失败
    return json.dumps({
        "error": "All news sources failed",
        "message": "无法从任何数据源获取新闻，请稍后重试",
        "ticker": ticker
    }, ensure_ascii=False)


def _fetch_from_yfinance(symbol: str, query: Optional[str]) -> Optional[str]:
    """从 yfinance 获取新闻"""
    try:
        print(f"--- [Tool] 尝试从 yfinance 获取新闻: {symbol} ---")
        stock = yf.Ticker(symbol)
        news_list = stock.news
        
        if not news_list:
            print(f"--- [Tool] yfinance 未返回新闻 ---")
            return None
        
        print(f"--- [Tool] yfinance 获取到 {len(news_list)} 条新闻 ---")
        return _rank_and_format_news(news_list, symbol, query, "yfinance")
        
    except Exception as e:
        print(f"--- [Tool] yfinance 失败: {str(e)} ---")
        return None


def _fetch_from_newsapi(symbol: str, query: Optional[str]) -> Optional[str]:
    """从 NewsAPI 获取新闻"""
    try:
        newsapi_key = settings.NEWSAPI_KEY
        if not newsapi_key:
            print(f"--- [Tool] NewsAPI Key 未配置，跳过 ---")
            return None
        
        print(f"--- [Tool] 尝试从 NewsAPI 获取新闻: {symbol} ---")
        
        # 构建搜索关键词
        company_names = {
            "AAPL": "Apple", "TSLA": "Tesla", "NVDA": "NVIDIA",
            "MSFT": "Microsoft", "GOOGL": "Google", "AMZN": "Amazon",
            "002594.SZ": "BYD", "600519.SS": "Moutai"
        }
        search_query = company_names.get(symbol, symbol)
        if query:
            search_query += f" {query}"
        
        url = "https://newsapi.org/v2/everything"
        params = {
            "q": search_query,
            "apiKey": newsapi_key,
            "language": "en",
            "sortBy": "publishedAt",
            "pageSize": 20
        }
        
        with httpx.Client(timeout=10.0) as client:
            response = client.get(url, params=params)
            
            if response.status_code != 200:
                print(f"--- [Tool] NewsAPI 返回错误: {response.status_code} ---")
                return None
            
            data = response.json()
            articles = data.get("articles", [])
            
            if not articles:
                print(f"--- [Tool] NewsAPI 未返回新闻 ---")
                return None
            
            print(f"--- [Tool] NewsAPI 获取到 {len(articles)} 条新闻 ---")
            
            # 转换为统一格式
            news_list = []
            for article in articles:
                news_list.append({
                    "uuid": article.get("url", ""),
                    "title": article.get("title", ""),
                    "publisher": article.get("source", {}).get("name", ""),
                    "link": article.get("url", ""),
                    "providerPublishTime": int(pd.Timestamp(article.get("publishedAt", "")).timestamp()) if article.get("publishedAt") else 0
                })
            
            return _rank_and_format_news(news_list, symbol, query, "NewsAPI")
            
    except Exception as e:
        print(f"--- [Tool] NewsAPI 失败: {str(e)} ---")
        return None


def _fetch_from_finnhub(symbol: str, query: Optional[str]) -> Optional[str]:
    """从 Finnhub 获取新闻"""
    try:
        finnhub_key = settings.FINNHUB_KEY
        if not finnhub_key:
            print(f"--- [Tool] Finnhub Key 未配置，跳过 ---")
            return None
        
        print(f"--- [Tool] 尝试从 Finnhub 获取新闻: {symbol} ---")
        
        # Finnhub 只支持美股代码，去掉后缀
        clean_symbol = symbol.split('.')[0]
        
        url = "https://finnhub.io/api/v1/company-news"
        from_date = (pd.Timestamp.now() - pd.Timedelta(days=7)).strftime("%Y-%m-%d")
        to_date = pd.Timestamp.now().strftime("%Y-%m-%d")
        
        params = {
            "symbol": clean_symbol,
            "token": finnhub_key,
            "from": from_date,
            "to": to_date
        }
        
        with httpx.Client(timeout=10.0) as client:
            response = client.get(url, params=params)
            
            if response.status_code != 200:
                print(f"--- [Tool] Finnhub 返回错误: {response.status_code} ---")
                return None
            
            articles = response.json()
            
            if not articles:
                print(f"--- [Tool] Finnhub 未返回新闻 ---")
                return None
            
            print(f"--- [Tool] Finnhub 获取到 {len(articles)} 条新闻 ---")
            
            # 转换为统一格式
            news_list = []
            for article in articles:
                news_list.append({
                    "uuid": str(article.get("id", "")),
                    "title": article.get("headline", ""),
                    "publisher": article.get("source", ""),
                    "link": article.get("url", ""),
                    "providerPublishTime": article.get("datetime", 0)
                })
            
            return _rank_and_format_news(news_list, symbol, query, "Finnhub")
            
    except Exception as e:
        print(f"--- [Tool] Finnhub 失败: {str(e)} ---")
        return None


def _rank_and_format_news(news_list: list, symbol: str, query: Optional[str], source: str) -> str:
    """使用 FlashRank 对新闻进行重排序并格式化输出"""
    try:
        # 构建 FlashRank 需要的文档列表
        passages = []
        for news in news_list:
            title = news.get('title', '')
            publisher = news.get('publisher', '')
            text = f"{title} - {publisher}"
            passages.append({
                "id": news.get('uuid', ''),
                "text": text,
                "meta": {}
            })
        
        # 设置查询文本
        if query is None:
            query = "financial news and market analysis"
        
        print(f"--- [Tool] 使用查询: '{query}' 进行语义重排序 ---")
        
        # 使用 FlashRank 进行重排序
        rerank_request = RerankRequest(query=query, passages=passages)
        rerank_results = ranker.rerank(rerank_request)
        
        # 提取 Top-5 新闻
        top_k = 5
        ranked_news = []
        
        for result in rerank_results[:top_k]:
            original_news = next(
                (n for n in news_list if n.get('uuid') == result['id']),
                None
            )
            
            if original_news:
                ranked_news.append({
                    "title": original_news.get('title', 'N/A'),
                    "publisher": original_news.get('publisher', 'N/A'),
                    "link": original_news.get('link', 'N/A'),
                    "providerPublishTime": original_news.get('providerPublishTime', 0),
                    "relevance_score": float(result['score'])  # 转换为 Python float
                })
        
        print(f"--- [Tool] 重排序完成，返回 Top-{len(ranked_news)} 新闻（来源: {source}）---")
        
        return json.dumps({
            "ticker": symbol,
            "query": query,
            "news_count": len(ranked_news),
            "news": ranked_news,
            "source": source
        }, ensure_ascii=False)
        
    except Exception as e:
        print(f"--- [Tool] 重排序失败: {str(e)} ---")
        return None