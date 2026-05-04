"""外部智能体调用的同步非流式工具 API（全能网关）。"""
from __future__ import annotations

import logging
import traceback
from typing import Any

from fastapi import APIRouter, HTTPException
from langchain_core.messages import BaseMessage, HumanMessage
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

router = APIRouter(tags=["tool"])


class FinSightOmniQuery(BaseModel):
    query: str = Field(..., description="用户提问")
    use_kb: bool = Field(False, description="为 True 时强制走知识库节点并启用检索")
    kb_name: str = Field("default", description="知识库名称")


def _message_content(msg: BaseMessage | dict[str, Any]) -> str:
    if isinstance(msg, dict):
        return str(msg.get("content") or "").strip()
    return str(getattr(msg, "content", None) or "").strip()


def _extract_final_answer(state: dict[str, Any]) -> str:
    fr = (state.get("full_report") or "").strip()
    if fr:
        return fr
    msgs = state.get("messages") or []
    for m in reversed(msgs):
        role = getattr(m, "type", None)
        if role is None and isinstance(m, dict):
            role = m.get("type")
        if role not in ("ai", "assistant"):
            continue
        text = _message_content(m)
        if text:
            return text
    return ""


def _friendly_graph_error(exc: Exception) -> str:
    detail = str(exc)
    if "402" in detail or "balance" in detail.lower():
        return "API 余额不足，请检查账户额度"
    if "401" in detail:
        return "API Key 校验失败"
    return "系统执行出错，请稍后重试"


@router.post("/tool/ask_finsight")
async def ask_finsight(body: FinSightOmniQuery):
    """同步执行 LangGraph，返回最终文本（知识库 / 新闻 / 研报等）。"""
    q = (body.query or "").strip()
    if not q:
        raise HTTPException(status_code=422, detail="query 不能为空")

    from app.agents.graph import app_graph

    if app_graph is None:
        logger.error("ask_finsight: app_graph 未初始化")
        raise HTTPException(
            status_code=503,
            detail="推理服务未就绪，请稍后重试",
        )

    use_kb = bool(body.use_kb)
    initial_input: dict[str, Any] = {
        "messages": [HumanMessage(content=q)],
        "knowledge_base_name": (body.kb_name or "").strip() or "default",
        "use_knowledge_retrieval": use_kb,
        "force_knowledge_agent": use_kb,
    }

    try:
        final_state = await app_graph.ainvoke(initial_input)
    except HTTPException:
        raise
    except Exception as e:
        logger.error("ask_finsight Graph 执行失败:\n%s", traceback.format_exc())
        raise HTTPException(
            status_code=503,
            detail=_friendly_graph_error(e),
        ) from e

    if not isinstance(final_state, dict):
        logger.error("ask_finsight: 非预期状态类型 %s", type(final_state))
        raise HTTPException(status_code=503, detail="系统返回格式异常，请稍后重试")

    data = _extract_final_answer(final_state)
    if not data:
        raise HTTPException(status_code=503, detail="未生成有效回复，请稍后重试")

    return {
        "status": "success",
        "data": data,
        "source": "FinSight Platform",
    }
