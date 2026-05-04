"""技能处理器：汇总宏观指标（如 FRED 等）形成雷达式快照，供研报宏观章节使用。"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import httpx


@dataclass(frozen=True)
class SeriesSpec:
    key: str
    name: str
    fred_series_id: Optional[str] = None
    unit: str = ""


_US_SPECS: List[SeriesSpec] = [
    SeriesSpec(key="cpi_yoy", name="CPI同比", fred_series_id="CPIAUCSL", unit="%"),
    SeriesSpec(key="fed_funds", name="联邦基金利率", fred_series_id="FEDFUNDS", unit="%"),
    SeriesSpec(key="us10y", name="10Y国债收益率", fred_series_id="DGS10", unit="%"),
]


def _trend_desc(values: List[float]) -> str:
    if not values:
        return "未知"
    if len(values) < 3:
        return "数据不足"
    last = values[-1]
    prev_avg = sum(values[:-1]) / max(1, len(values) - 1)
    delta = last - prev_avg
    if abs(delta) < 1e-6:
        return "震荡"
    if abs(delta) < (0.05 if abs(last) > 1 else 0.005):
        return "震荡偏稳"
    return "上行" if delta > 0 else "下行"


async def _fred_observations(series_id: str, api_key: str, limit: int = 8) -> List[Tuple[str, Optional[float]]]:
    url = "https://api.stlouisfed.org/fred/series/observations"
    params = {
        "series_id": series_id,
        "api_key": api_key,
        "file_type": "json",
        "sort_order": "desc",
        "limit": str(int(limit)),
    }
    async with httpx.AsyncClient(timeout=18.0, trust_env=False) as client:
        r = await client.get(url, params=params)
        r.raise_for_status()
        data = r.json()
    obs = data.get("observations") or []
    out: List[Tuple[str, Optional[float]]] = []
    for o in reversed(obs):
        date = str(o.get("date") or "")
        v = o.get("value")
        try:
            fv = float(v)
        except Exception:
            fv = None
        out.append((date, fv))
    return out


def _calc_yoy_from_level_obs(obs: List[Tuple[str, Optional[float]]]) -> Optional[float]:
    vals = [v for _, v in obs if isinstance(v, (int, float))]
    if len(vals) < 13:
        return None
    last = float(vals[-1])
    prev = float(vals[-13])
    if prev == 0:
        return None
    return (last / prev - 1.0) * 100.0


async def _cn_macro_placeholder() -> Dict[str, Any]:
    url = (os.getenv("CN_MACRO_HTTP_ENDPOINT") or "").strip()
    if url:
        try:
            async with httpx.AsyncClient(timeout=15.0, trust_env=False) as client:
                r = await client.get(url)
                r.raise_for_status()
                data = r.json()
            if isinstance(data, dict):
                return {"source": "api", "data": data}
        except Exception:
            pass
    data = {
        "cpi_yoy": {"value": 0.8, "unit": "%", "trend": "震荡偏稳"},
        "lpr_1y": {"value": 3.45, "unit": "%", "trend": "震荡"},
        "cn10y": {"value": 2.35, "unit": "%", "trend": "下行"},
    }
    return {"source": "mock", "data": data}


def _format_markdown(region: str, source: str, data: Dict[str, Any]) -> str:
    def _fmt(v: Any, unit: str = "") -> str:
        if v is None or v == "":
            return "—"
        try:
            f = float(v)
            if unit == "%":
                return f"{f:.2f}{unit}"
            return f"{f:.3f}{unit}" if isinstance(v, float) else f"{v}{unit}"
        except Exception:
            return f"{v}{unit}"

    lines: List[str] = [
        "### 宏观雷达（水位线快照）",
        "",
        f"- **区域**: {region}",
        f"- **数据源**: {source}",
        "",
        "#### 核心指标",
        "",
        "| 指标 | 最新值 | 趋势 | 含义（简版） |",
        "|---|---:|---|---|",
    ]
    if region.upper() == "CN":
        name_map = {"cpi_yoy": "CPI同比", "lpr_1y": "LPR（1年）", "cn10y": "10Y国债收益率"}
        meaning = {
            "cpi_yoy": "通胀上行→政策收紧概率↑；下行→宽松空间↑",
            "lpr_1y": "贷款成本变化→影响信用扩张与估值贴现",
            "cn10y": "无风险利率变化→影响全市场估值中枢",
        }
        for k in ("cpi_yoy", "lpr_1y", "cn10y"):
            it = data.get(k) or {}
            val = it.get("value")
            unit = it.get("unit") or ""
            trend = it.get("trend") or "未知"
            lines.append(f"| {name_map.get(k, k)} | {_fmt(val, unit)} | {trend} | {meaning.get(k, '')} |")
    else:
        meaning = {
            "cpi_yoy": "通胀趋势→影响降息/加息路径预期",
            "fed_funds": "政策利率→影响风险偏好与美元流动性",
            "us10y": "长端利率→影响估值贴现与股债相对吸引力",
        }
        for k in ("cpi_yoy", "fed_funds", "us10y"):
            it = data.get(k) or {}
            if "last_value" in it:
                val = it.get("last_value")
                unit = it.get("unit") or ""
                trend = it.get("trend") or "未知"
                name = it.get("name") or k
                lines.append(f"| {name} | {_fmt(val, unit)} | {trend} | {meaning.get(k, '')} |")
            else:
                val = it.get("value")
                unit = it.get("unit") or ""
                trend = it.get("trend") or "未知"
                name_map = {"cpi_yoy": "CPI同比", "fed_funds": "联邦基金利率", "us10y": "10Y国债收益率"}
                lines.append(f"| {name_map.get(k, k)} | {_fmt(val, unit)} | {trend} | {meaning.get(k, '')} |")
    lines.append("")
    lines.append("#### 趋势解读（可用于风控节点引用）")
    lines.append("")
    lines.append("- **利率/收益率上行**：贴现率上升、估值承压；债券吸引力上升，风险偏好可能下降。")
    lines.append("- **利率/收益率下行**：贴现率下降、估值支撑增强；风险偏好可能修复，但需警惕“衰退式下行”。")
    lines.append("- **通胀上行**：政策收紧概率与再通胀担忧上升；通胀下行则相反。")
    return "\n".join(lines).strip()


async def execute(**kwargs: Any) -> str:
    region = str(kwargs.get("region") or "US").strip().upper()
    if region == "CN":
        snap = await _cn_macro_placeholder()
        return _format_markdown("CN", snap.get("source") or "mock", snap.get("data") or {})

    api_key = (os.getenv("FRED_API_KEY") or "").strip()
    if not api_key:
        mock = {
            "cpi_yoy": {"value": 3.1, "unit": "%", "trend": "下行"},
            "fed_funds": {"value": 4.75, "unit": "%", "trend": "震荡偏稳"},
            "us10y": {"value": 4.10, "unit": "%", "trend": "震荡"},
        }
        return _format_markdown("US", "mock", mock)

    data_out: Dict[str, Any] = {}
    for spec in _US_SPECS:
        if not spec.fred_series_id:
            continue
        limit = 18 if spec.key == "cpi_yoy" else 8
        obs = await _fred_observations(spec.fred_series_id, api_key, limit=limit)
        vals = [v for _, v in obs if isinstance(v, (int, float))]
        if spec.key == "cpi_yoy":
            last_val = _calc_yoy_from_level_obs(obs)
        else:
            last_val = vals[-1] if vals else None
        data_out[spec.key] = {
            "name": spec.name,
            "series_id": spec.fred_series_id,
            "last_value": last_val,
            "unit": spec.unit,
            "trend": _trend_desc([float(x) for x in vals]) if vals else "未知",
            "observations": [{"date": d, "value": v} for d, v in obs][-6:],
        }

    return _format_markdown("US", "fred", data_out)

