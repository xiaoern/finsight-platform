"""LangGraph Agent 状态类型：消息、路由令牌、意图、知识库开关、原始数据与推理链等。"""
from typing import Annotated, List, Sequence, TypedDict

try:
    from typing import NotRequired
except ImportError:
    from typing_extensions import NotRequired

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages


class AgentState(TypedDict):
    # 所有 Agent 的对话历史
    messages: Annotated[Sequence[BaseMessage], add_messages]
    # 下一个要执行的节点（令牌）
    next_node: str
    # 用户意图类型：'full_research' (完整研报) / 'knowledge_base' (知识库问答) / 'data_research' (数据调研) / 'chat' (普通对话)
    intent_type: str
    # 知识库名称
    knowledge_base_name: str
    # 是否启用知识库检索（关则仅按意图走新闻摘要 / 完整研报 / 闲聊）
    use_knowledge_retrieval: bool
    # 外部全能网关等：为 True 时意图分类器直接路由至 knowledge_agent（与 use_knowledge_retrieval 配合）
    force_knowledge_agent: NotRequired[bool]
    # 存储获取到的原始数据（新闻、财报文本）
    raw_data: dict
    # 存储量化分析生成的图表数据 (JSON 格式)
    quant_results: dict
    # 专门存储 Risk Manager (DeepSeek-R1) 的思维链
    reasoning_chain: str
    # 风险审计节点是否已在本轮流水线中完成（供 supervisor 使用，避免扫全文「风险」误判）
    risk_audit_completed: NotRequired[bool]
    # 已处理的文件列表（如 PDF 解析后的文本路径）
    context_files: List[str]

    # -------- 文档导出（doc_architect）--------
    export_requested: NotRequired[bool]
    export_file_format: NotRequired[str]  # docx|pdf
    export_template_style: NotRequired[str]  # formal|simple
    export_company_name: NotRequired[str]
    export_file_url: NotRequired[str]

    # -------- 调试/打点 --------
    request_id: NotRequired[str]

    # -------- 推理模型开关 --------
    # 风控阶段是否使用 reasoner（慢但更审慎）；否则走 chat（快）
    risk_use_reasoner: NotRequired[bool]