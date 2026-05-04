"""
供 LangGraph 绑定的 RAG 工具：封装知识库向量+关键词检索，返回拼接上下文字符串。
"""
from langchain_core.tools import tool
from typing import List, Dict, Any
from app.core.database import AsyncSessionLocal
from app.services.knowledge import kb_context_year_preamble, knowledge_service


@tool
async def retrieve_knowledge(query: str, top_k: int = 10, knowledge_base_name: str = None) -> str:
    """
    从知识库中检索相关文档片段。
    
    适用场景：
    - 用户询问涉及宏观政策、行业深度分析
    - 需要参考私有财报、研报、量化策略文档
    - 用户明确提到"根据我上传的文档"、"参考知识库"等
    
    Args:
        query: 检索查询文本（如"比亚迪2023年财报营收情况"）
        top_k: 返回最相关的前 k 个文档片段（默认 10，与对话侧 KB_CHAT_TOP_K 一致）
        knowledge_base_name: 指定知识库名称（如"比亚迪研报"），不指定则搜索所有知识库
    
    Returns:
        检索到的文档内容，格式化为字符串
    """
    async with AsyncSessionLocal() as db:
        try:
            results = await knowledge_service.search_similar_chunks(
                query, db, top_k, knowledge_base_name
            )
            
            if not results:
                return "知识库中未找到相关内容。建议用户上传相关文档。"

            pre = kb_context_year_preamble(results)
            # 格式化检索结果
            formatted_results = []
            if pre.strip():
                formatted_results.append(pre.strip())
            for idx, result in enumerate(results, 1):
                kb_name = result.get('knowledge_base_name', 'default')
                formatted_results.append(
                    f"【文档 {idx}】来源: {result['filename']} (知识库: {kb_name}, 相似度: {result['similarity']:.2%})\n"
                    f"{result['content']}\n"
                )
            
            return "\n".join(formatted_results)
        
        except Exception as e:
            return f"知识库检索失败: {str(e)}"


# 导出工具供 LangGraph 使用
__all__ = ["retrieve_knowledge"]

