"""LangGraph 工作流定义：编译多节点智能体图，提供 init_graph/cleanup 供应用启停。"""
from langgraph.graph import StateGraph, END
from app.agents.state import AgentState
from app.agents.nodes import (
    intent_classifier_node, chat_agent_node, knowledge_agent_node,
    supervisor_node, data_scout_node, quant_analyst_node,
    risk_manager_node, editor_node, news_summarizer_node, tool_assistant_node,
    doc_architect_node
)
import asyncio

app_graph = None
_graph_lock = asyncio.Lock()


async def init_graph():
    """编译 LangGraph 工作流（多轮上下文由 chat_memory + DB 提供，不使用 LangGraph checkpointer）。"""
    global app_graph

    async with _graph_lock:
        # 如果已经初始化过，直接返回
        if app_graph is not None:
            print("[DEBUG] Graph already initialized, skipping...")
            return None

        print("[DEBUG] Starting init_graph...")
        workflow = StateGraph(AgentState)

        # 1. 注册所有节点
        workflow.add_node("intent_classifier", intent_classifier_node)
        workflow.add_node("chat_agent", chat_agent_node)
        workflow.add_node("knowledge_agent", knowledge_agent_node)
        workflow.add_node("supervisor", supervisor_node)
        workflow.add_node("data_scout", data_scout_node)
        workflow.add_node("tool_assistant", tool_assistant_node)
        workflow.add_node("quant_analyst", quant_analyst_node)
        workflow.add_node("risk_manager", risk_manager_node)
        workflow.add_node("editor", editor_node)
        workflow.add_node("doc_architect", doc_architect_node)
        workflow.add_node("news_summarizer", news_summarizer_node)

        # 2. 设置入口点
        workflow.set_entry_point("intent_classifier")

        # 3. 意图分类器：仅「研报 supervisor」或「对话入口 chat」或「数据调研/结束」
        workflow.add_conditional_edges(
            "intent_classifier",
            lambda x: x["next_node"],
            {
                "chat_agent": "chat_agent",
                "data_scout": "data_scout",
                "supervisor": "supervisor",
                "end": END,
            },
        )

        # 4. chat_agent：纯聊结束；或转知识库 / 工具助手
        workflow.add_conditional_edges(
            "chat_agent",
            lambda x: x.get("next_node", "end"),
            {
                "end": END,
                "knowledge_agent": "knowledge_agent",
                "tool_assistant": "tool_assistant",
            },
        )
        workflow.add_edge("knowledge_agent", END)
        workflow.add_edge("tool_assistant", END)

        # 5. Supervisor 的动态路由
        workflow.add_conditional_edges(
            "supervisor",
            lambda x: x["next_node"],
            {
                "data_scout": "data_scout",
                "quant_analyst": "quant_analyst",
                "risk_manager": "risk_manager",
                "editor": "editor",
                "end": END
            }
        )

        # 6. 每个角色执行完后的路由
        workflow.add_conditional_edges(
            "data_scout",
            lambda x: x.get("next_node", "supervisor"),
            {
                "supervisor": "supervisor",
                "news_summarizer": "news_summarizer",  # 允许 Data Scout 直接把数据交给新闻摘要节点
                "end": END
            }
        )
        workflow.add_edge("quant_analyst", "supervisor")
        workflow.add_edge("risk_manager", "supervisor")
        # editor 之后可选导出（若无导出需求则 doc_architect 直接 end）
        workflow.add_edge("editor", "doc_architect")
        workflow.add_edge("doc_architect", END)
        workflow.add_edge("news_summarizer", END)

        app_graph = workflow.compile()

        print("[DEBUG] app_graph compiled successfully")

        return None


async def cleanup_graph():
    """释放编译后的图实例。"""
    global app_graph

    async with _graph_lock:
        app_graph = None
        print("[DEBUG] Graph cleaned up")