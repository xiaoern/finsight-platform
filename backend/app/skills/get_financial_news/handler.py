"""技能处理器：按标的与关键词检索财经新闻摘要，供 Agent 引用。"""
from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from typing import Any


async def execute(**kwargs: Any) -> str:
    import asyncio

    ticker = str(kwargs.get("ticker") or "").strip()
    query = kwargs.get("query")
    query_s = None if query is None else str(query)
    if query_s is None or not query_s.strip():
        query_s = "近期新闻 业绩 政策 风险"

    async def _llm_render_news_report(*, ticker: str, query: str, source: str, news: list[dict]) -> str:
        from langchain_openai import ChatOpenAI
        from langchain_core.messages import HumanMessage, SystemMessage
        from app.core.config import settings

        provider = (getattr(settings, "LLM_PROVIDER", "deepseek") or "deepseek").strip().lower()
        if provider == "minimax":
            api_key = getattr(settings, "MINIMAX_API_KEY", None)
            base_url = getattr(settings, "MINIMAX_BASE_URL", None)
            model = getattr(settings, "MINIMAX_MODEL_CHAT", "MiniMax-M2.7")
        else:
            api_key = getattr(settings, "DEEPSEEK_API_KEY", None)
            base_url = getattr(settings, "DEEPSEEK_BASE_URL", None)
            model = getattr(settings, "DEEPSEEK_MODEL_CHAT", "deepseek-chat")

        llm = ChatOpenAI(
            model=str(model),
            openai_api_key=str(api_key or ""),
            openai_api_base=str(base_url or ""),
            timeout=60,
            max_tokens=1600,
        )
        system = (
            "你是 FinSight AI 的新闻分析专家。你将得到一个股票/公司的新闻列表（已按相关性排序）。\n"
            "请生成一份结构化的中文新闻解读报告：\n"
            "1) 开头 1-2 句总览（抓主线）\n"
            "2) 📰 相关新闻详情：逐条列出（至少 Top-5）\n"
            "   - 标题\n"
            "   - 来源 + 时间（若时间缺失可省略）\n"
            "   - 链接（原样输出 URL）\n"
            "   - 相关性（用 ⭐1~5 表示，结合 relevance_score；若分数缺失就基于语义判断）\n"
            "   - 分析：2-4 句，必须紧扣标题信息，不要套话\n"
            "3) 📊 综合分析：3-6 条要点\n"
            "4) 💡 关注建议：3-6 条可执行建议\n"
            "5) 末尾注明数据来源（例如“东方财富(eastmoney_cn)”）\n\n"
            "约束：不编造未提供的事实；输出 Markdown；不要输出代码块。"
        )
        payload = {"ticker": ticker, "query": query, "source": source, "news": news[:10]}
        resp = await llm.ainvoke(
            [SystemMessage(content=system), HumanMessage(content=json.dumps(payload, ensure_ascii=False))]
        )
        return (resp.content or "").strip()

    def _brief_insight_from_title(title: str) -> str:
        t = (title or "").strip()
        if not t:
            return "标题信息不足，建议点击链接查看全文并结合公告/财报交叉验证。"
        rules = [
            (r"涨价|提价|合同价|零售价|出厂价", "事件：价格/渠道政策调整。关注提价对量价、渠道库存、毛利率与市场预期的影响。"),
            (r"回购|增持", "事件：回购/增持信号。通常利好短期情绪，需结合回购规模、价格区间与现金流评估持续性。"),
            (r"免去|辞职|离任|董事会秘书|财务总监|高管", "事件：人事变动。关注治理结构、财务口径与经营节奏是否变化。"),
            (r"业绩|财报|净利润|营收|预告|指引", "事件：业绩相关信息。建议核对同比/环比、费用率与现金流，区分一次性因素。"),
            (r"处罚|监管|立案|调查|风险|诉讼", "事件：监管/合规或负面风险。需关注事件性质、影响范围与后续披露。"),
            (r"政策|工信部|发改委|央行|国常会", "事件：政策动向。需判断是否直接作用于行业需求/税费/渠道与估值体系。"),
        ]
        for pat, msg in rules:
            if re.search(pat, t):
                return msg
        return "信息点：标题未包含明确财务动作，建议点击链接核对关键事实与影响路径。"

    def _fallback_news_report(ticker: str, query: str, source: str, news: list[dict]) -> str:
        q_used = str(query or "").strip()
        lines = [
            f"### {ticker} 相关新闻解读",
            "",
            f"- **关注点**: {q_used}" if q_used else None,
            f"- **数据来源**: {source}",
            "",
            "#### 总览",
        ]
        lines = [x for x in lines if x]

        risk_titles: list[str] = []
        for item in news[:5]:
            title = str(item.get("title") or "")
            if re.search(r"处罚|监管|立案|调查|诉讼|风险|暴雷|质疑|下滑|违约|波动", title):
                risk_titles.append(title)

        if risk_titles:
            lines.extend([
                f"近期检索到与 **{ticker}** 相关的新闻中，存在一定负面或风险导向信息，主要集中在：{risk_titles[0]}。",
                "这些内容更像是风险线索而非结论，建议结合公告原文与财报口径交叉核实。",
            ])
        else:
            lines.extend([
                f"近期检索到的 **{ticker}** 相关新闻里，未看到非常明确、集中爆发式的重大负面事件标题。",
                "当前结果更适合作为舆情筛查线索，若需更严格判断，建议继续核对监管公告、公司公告与交易所问询。",
            ])

        lines.extend(["", "#### 📰 相关新闻详情"])

        def _fmt_time(ts: Any) -> str:
            try:
                i = int(ts)
            except Exception:
                return ""
            if i <= 0:
                return ""
            try:
                return datetime.fromtimestamp(i, tz=timezone.utc).astimezone().strftime("%Y-%m-%d %H:%M")
            except Exception:
                return ""

        for i, item in enumerate(news[:5], 1):
            title = str(item.get("title") or "（无标题）")
            pub = str(item.get("publisher") or "未知来源")
            link = str(item.get("link") or "")
            t = _fmt_time(item.get("providerPublishTime"))
            score = item.get("relevance_score")
            stars = "⭐⭐⭐"
            try:
                score_f = float(score)
                if score_f >= 0.9:
                    stars = "⭐⭐⭐⭐⭐"
                elif score_f >= 0.75:
                    stars = "⭐⭐⭐⭐"
                elif score_f >= 0.55:
                    stars = "⭐⭐⭐"
                elif score_f >= 0.35:
                    stars = "⭐⭐"
                else:
                    stars = "⭐"
            except Exception:
                pass

            lines.append(f"##### {i}. {title}")
            meta_bits = [f"**来源**: {pub}"]
            if t:
                meta_bits.append(f"**时间**: {t}")
            meta_bits.append(f"**相关性**: {stars}")
            lines.append("- " + " | ".join(meta_bits))
            if link:
                lines.append(f"- **链接**: {link}")
            lines.append(f"- **分析**: {_brief_insight_from_title(title)}")
            lines.append("")

        lines.extend([
            "#### 📊 综合分析",
            "- 当前结果更适合做舆情初筛，是否构成实质性利空仍需看事件级别与官方披露。",
            "- 若标题集中出现监管、处罚、诉讼、经营异常等词，通常需要进一步追踪后续公告。",
            "- 对消费龙头类公司，舆情影响通常还需结合渠道、价格体系、业绩兑现情况一并判断。",
            "",
            "#### 💡 关注建议",
            "- 重点核对新闻原文与公司公告，避免仅凭标题下结论。",
            "- 若你关心的是“是否存在实质性利空”，建议继续查监管处罚、问询函、业绩预警。",
            "- 可把时间范围缩小到近 7 天或近 30 天，进一步筛查最新负面舆情。",
            "",
            f"数据来源：{source}",
        ])
        return "\n".join(lines).strip()

    def _format_news_markdown(raw_json: str, ticker: str, query: str) -> str:
        try:
            data = json.loads(raw_json) if isinstance(raw_json, str) else raw_json
        except Exception:
            return raw_json if isinstance(raw_json, str) else json.dumps(raw_json, ensure_ascii=False, default=str)

        if isinstance(data, dict) and data.get("status") == "error":
            return "### 新闻获取失败\n\n" f"- **标的**: {ticker}\n" f"- **原因**: {data.get('error') or data.get('message') or '未知'}\n"

        if not isinstance(data, dict) or "news" not in data:
            return raw_json if isinstance(raw_json, str) else json.dumps(raw_json, ensure_ascii=False, default=str)

        news = data.get("news") or []
        if not isinstance(news, list) or not news:
            return "### 相关新闻\n\n" f"- **标的**: {ticker}\n" "- 暂未获取到新闻条目。\n"

        source = data.get("source") or "unknown"
        q_used = (data.get("query") if isinstance(data, dict) else None) or query
        q_used = str(q_used).strip() if q_used else ""

        lines = ["### 相关新闻（Top）", "", f"- **标的**: {ticker}", f"- **关注点**: {q_used}" if q_used else None, f"- **来源**: {source}", ""]
        lines = [x for x in lines if x]

        def _fmt_time(ts: Any) -> str:
            try:
                i = int(ts)
            except Exception:
                return ""
            if i <= 0:
                return ""
            try:
                return datetime.fromtimestamp(i, tz=timezone.utc).astimezone().strftime("%Y-%m-%d %H:%M")
            except Exception:
                return ""

        scores: list[float] = []
        for it in news:
            if isinstance(it, dict) and it.get("relevance_score") is not None:
                try:
                    scores.append(float(it.get("relevance_score")))
                except Exception:
                    pass
        show_score = False
        if scores:
            mx, mn = max(scores), min(scores)
            if (mx - mn) >= 0.01:
                show_score = True

        for i, item in enumerate(news[:10], 1):
            if not isinstance(item, dict):
                continue
            title = str(item.get("title") or "（无标题）")
            pub = str(item.get("publisher") or "未知来源")
            link = str(item.get("link") or "")
            t = _fmt_time(item.get("providerPublishTime"))
            score = item.get("relevance_score")
            try:
                score_s = f"{float(score):.3f}"
            except Exception:
                score_s = ""

            lines.append(f"#### {i}. **{title}**")
            meta_bits = [f"**来源**: {pub}"]
            if t:
                meta_bits.append(f"**时间**: {t}")
            if show_score and score_s:
                meta_bits.append(f"**相关度**: {score_s}")
            lines.append("- " + " | ".join(meta_bits))
            if link:
                lines.append(f"- **链接**: {link}")
            lines.append(f"- **简析**: {_brief_insight_from_title(title)}")
            lines.append("")
        return "\n".join([ln for ln in lines if ln is not None]).strip()

    try:
        from app.tools.market import get_financial_news  # noqa: WPS433

        raw = await get_financial_news.ainvoke({"ticker": ticker, "query": query_s})

        try:
            parsed = json.loads(raw) if isinstance(raw, str) else raw
        except Exception:
            parsed = None

        if isinstance(parsed, dict) and isinstance(parsed.get("news"), list) and parsed.get("news"):
            source = str(parsed.get("source") or "unknown")
            news_list = [x for x in parsed.get("news") if isinstance(x, dict)]
            try:
                report = await asyncio.wait_for(
                    _llm_render_news_report(
                        ticker=ticker,
                        query=query_s or "",
                        source=source,
                        news=news_list,
                    ),
                    timeout=20,
                )
                if report and report.strip().startswith("#"):
                    return report
            except Exception:
                pass
            return _fallback_news_report(ticker, query_s or "", source, news_list)

        return _format_news_markdown(raw, ticker, query_s)
    except Exception as e:
        return (
            "### 新闻获取失败\n\n"
            f"- **标的**: {ticker}\n"
            f"- **关注点**: {query_s or '（未指定）'}\n"
            f"- **错误**: {e}\n"
        )
