"""技能处理器：基于公开信息做技术与知识产权护城河类分析（可含占位/模拟数据路径）。"""
from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional

import httpx


async def execute(**kwargs: Any) -> str:
    company = str(kwargs.get("company_name") or "").strip()
    if not company:
        return json.dumps({"status": "error", "message": "company_name 不能为空"}, ensure_ascii=False)

    def _mock_patent_claim_summaries(company_name: str) -> List[Dict[str, Any]]:
        cn = (company_name or "").strip()
        return [
            {
                "patent_id": "MOCK-001",
                "title": f"{cn}：基于多传感融合的目标感知与跟踪方法",
                "claim_abstract": "提出一种融合相机、毫米波雷达与惯导的感知算法，通过时空对齐与置信度融合提升弱光/遮挡场景的鲁棒性。",
                "year": 2024,
            },
            {
                "patent_id": "MOCK-002",
                "title": f"{cn}：用于工业系统的控制策略与自适应参数整定",
                "claim_abstract": "提出一套分层控制策略，结合状态观测器与模型预测控制，在扰动变化下实现稳定性与响应速度兼顾。",
                "year": 2023,
            },
            {
                "patent_id": "MOCK-003",
                "title": f"{cn}：高可靠硬件架构与容错通信机制",
                "claim_abstract": "提出冗余硬件架构与容错总线协议，支持关键模块热备与故障隔离，降低单点故障对系统可用性的影响。",
                "year": 2022,
            },
            {
                "patent_id": "MOCK-004",
                "title": f"{cn}：数据闭环与在线学习的模型更新方法",
                "claim_abstract": "构建数据闭环与在线学习机制，利用边缘侧增量训练与云端蒸馏，提升模型迭代效率并控制推理开销。",
                "year": 2025,
            },
        ]

    async def _fetch_patent_data_placeholder(company_name: str) -> Optional[List[Dict[str, Any]]]:
        url = (os.getenv("TECH_IP_MOCK_HTTP_ENDPOINT") or "").strip()
        if not url:
            return None
        try:
            async with httpx.AsyncClient(timeout=15.0, trust_env=False) as client:
                r = await client.get(url, params={"company": company_name})
                r.raise_for_status()
                data = r.json()
            if isinstance(data, list):
                return data
            if isinstance(data, dict) and isinstance(data.get("patents"), list):
                return data["patents"]
        except Exception:
            return None
        return None

    async def _llm_classify_and_summarize(company_name: str, items: List[Dict[str, Any]]) -> Dict[str, Any]:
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
            timeout=90,
            max_tokens=1200,
        )
        prompt = (
            "你是一名技术情报分析师，擅长从专利权利要求书摘要中提炼企业技术护城河。\n"
            "请完成两件事：\n"
            "1) 将每条专利按技术方向分类（可多选），推荐的分类标签：\n"
            "   - 感知算法\n"
            "   - 控制策略\n"
            "   - 硬件架构\n"
            "   - 通信/系统\n"
            "   - 数据闭环/在线学习\n"
            "   - 制造/工艺\n"
            "   - 其它\n"
            "2) 基于分类分布，输出该公司的技术壁垒深度总结：核心优势是什么、壁垒来自哪里、可持续性如何、潜在短板是什么。\n\n"
            "输出必须是严格 JSON，不要 markdown，不要解释。\n"
            "JSON schema：\n"
            "{\n"
            '  "company": str,\n'
            '  "categories": { "标签": {"count": int, "patent_ids": [str]} },\n'
            '  "moat_summary": str,\n'
            '  "key_claims": [ {"patent_id": str, "why_it_matters": str} ]\n'
            "}\n"
        )
        payload = {
            "company": company_name,
            "patents": [
                {
                    "patent_id": it.get("patent_id"),
                    "title": it.get("title"),
                    "year": it.get("year"),
                    "claim_abstract": it.get("claim_abstract"),
                }
                for it in items
            ],
        }
        resp = await llm.ainvoke(
            [SystemMessage(content=prompt), HumanMessage(content=json.dumps(payload, ensure_ascii=False))]
        )
        raw = (resp.content or "").strip()
        try:
            return json.loads(raw)
        except Exception:
            import re

            m = re.search(r"\{[\s\S]*\}", raw)
            if m:
                return json.loads(m.group(0))
            raise

    def _format_markdown(company: str, source: str, result: Dict[str, Any]) -> str:
        cats = result.get("categories") or {}
        moat = (result.get("moat_summary") or "").strip()
        key_claims = result.get("key_claims") or []
        lines: List[str] = [
            f"### 技术护城河（专利维度）— {company}",
            "",
            f"- **数据源**: {source}",
            "",
            "#### 专利技术方向分布（摘要）",
        ]
        if isinstance(cats, dict) and cats:
            for k, v in cats.items():
                if not isinstance(v, dict):
                    continue
                cnt = v.get("count")
                pids = v.get("patent_ids") or []
                pids_s = "、".join([str(x) for x in pids][:6])
                lines.append(f"- **{k}**：{cnt}（示例: {pids_s}）" if pids_s else f"- **{k}**：{cnt}")
        else:
            lines.append("- （未能解析到分类分布）")
        lines += [
            "",
            "#### 护城河总结",
            moat or "（未能生成护城河总结）",
            "",
            "#### 关键权利要求要点（Why it matters）",
        ]
        if isinstance(key_claims, list) and key_claims:
            for it in key_claims[:6]:
                if not isinstance(it, dict):
                    continue
                pid = it.get("patent_id") or ""
                why = (it.get("why_it_matters") or "").strip()
                lines.append(f"- **{pid}**：{why}" if pid else f"- {why}")
        else:
            lines.append("- （未输出关键要点）")
        return "\n".join(lines).strip()

    data = await _fetch_patent_data_placeholder(company)
    items = data if data else _mock_patent_claim_summaries(company)
    try:
        out = await _llm_classify_and_summarize(company, items)
        src = "api" if data else "mock"
        return _format_markdown(company, src, out)
    except Exception as e:
        return (
            f"### 技术护城河（专利维度）— {company}\n\n"
            f"- **状态**: 失败\n"
            f"- **原因**: LLM 分类/总结失败（可检查 API Key/网络）\n"
            f"- **错误**: {e}\n"
        )

