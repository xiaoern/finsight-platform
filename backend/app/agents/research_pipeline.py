"""研报流水线：判断各阶段是否真正产出，供 supervisor 路由，避免仅凭 None/空 dict 或正文关键词误判。"""
from __future__ import annotations

from typing import Any


def market_data_gathered(raw_data: Any) -> bool:
    """Data Scout 是否已拉到可用的市场/工具结果（排除仅有占位文案）。"""
    if not isinstance(raw_data, dict):
        return False
    if raw_data.get("status") == "error":
        return False
    ohlcv = raw_data.get("ohlcv_records")
    if isinstance(ohlcv, list) and len(ohlcv) > 0:
        return True
    tools = raw_data.get("tool_outputs")
    if isinstance(tools, list) and len(tools) > 0:
        return True
    data = raw_data.get("data")
    if isinstance(data, str):
        s = data.strip()
        if not s or s == "未获取到有效数据":
            return False
        return True
    if data is not None and str(data).strip():
        return True
    # 仅解析出代码不算“拿到数据”，否则下游会在缺失行情时被迫兜底/产生幻觉
    return False


def supervisor_next_required(state: Any) -> str:
    """
    研报流水线下一步：仅由「是否已有原始数据 / 量化 / 风险审计」决定。
    与 Supervisor 的 SOP 一致，且不调用 LLM，避免模型空输出、乱输出或只含无法匹配片段时被
    误解析为 end，导致整图静默结束、前端无任何 token/final_data。
    """
    if not isinstance(state, dict):
        return "data_scout"
    has_raw = market_data_gathered(state.get("raw_data"))
    has_quant = quant_stage_done(state.get("quant_results"))
    has_risk = bool(state.get("risk_audit_completed"))
    if not has_raw:
        return "data_scout"
    if not has_quant:
        return "quant_analyst"
    if not has_risk:
        return "risk_manager"
    return "editor"


def quant_stage_done(quant_results: Any) -> bool:
    """量化节点是否已执行完毕（含成功列表、仅 error 的 dict、或空列表等明确产出）。"""
    if quant_results is None:
        return False
    if isinstance(quant_results, list):
        return True
    if isinstance(quant_results, dict):
        return bool(quant_results)
    return True
