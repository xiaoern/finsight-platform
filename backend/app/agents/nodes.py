"""LangGraph 各节点实现：意图分类、监督路由、知识库/数据/量化/风控/编辑等 Agent 节点逻辑。"""
import asyncio
import re
import json
from typing import Optional
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage, ToolMessage
from app.core.config import settings
from app.agents.state import AgentState
from app.core.perf import aperf_block, perf_enabled
from app.core.stream_bus import publish as stream_publish
from app.agents.research_pipeline import (
    market_data_gathered,
    quant_stage_done,
    supervisor_next_required,
)
from app.core.sandbox import sandbox
from app.core import registry as tool_registry
from app.core.agent_loader import store as agent_store

# --- LLM Provider routing (DeepSeek/MiniMax OpenAI-compatible) ---
def _llm_cfg() -> dict:
    provider = (getattr(settings, "LLM_PROVIDER", "deepseek") or "deepseek").strip().lower()
    if provider == "minimax":
        key = (getattr(settings, "MINIMAX_API_KEY", None) or "").strip()
        base = (getattr(settings, "MINIMAX_BASE_URL", None) or "").strip()
        if not key:
            raise RuntimeError("LLM_PROVIDER=minimax 但未配置 MINIMAX_API_KEY")
        return {
            "provider": "minimax",
            "api_key": key,
            "base_url": base.rstrip("/"),
            "model_chat": (getattr(settings, "MINIMAX_MODEL_CHAT", None) or "MiniMax-M2.7").strip(),
            "model_reasoner": (getattr(settings, "MINIMAX_MODEL_REASONER", None) or "MiniMax-M2.7").strip(),
        }
    # default: deepseek
    key = (getattr(settings, "DEEPSEEK_API_KEY", None) or "").strip()
    base = (getattr(settings, "DEEPSEEK_BASE_URL", None) or "").strip()
    if not key:
        raise RuntimeError("LLM_PROVIDER=deepseek 但未配置 DEEPSEEK_API_KEY")
    return {
        "provider": "deepseek",
        "api_key": key,
        "base_url": base.rstrip("/"),
        "model_chat": (getattr(settings, "DEEPSEEK_MODEL_CHAT", None) or "deepseek-chat").strip(),
        "model_reasoner": (getattr(settings, "DEEPSEEK_MODEL_REASONER", None) or "deepseek-reasoner").strip(),
    }


# --- 1. 初始化模型 ---
_cfg = _llm_cfg()
# 意图二分类等轻任务用 chat 模型，避免每轮先走 reasoner（延迟与费用明显更高）
fast_chat_llm = ChatOpenAI(
    model=_cfg["model_chat"],
    openai_api_key=_cfg["api_key"],
    openai_api_base=_cfg["base_url"],
    timeout=45,
    temperature=0,
    max_tokens=32,
)
reasoning_llm = ChatOpenAI(
    model=_cfg["model_reasoner"],
    openai_api_key=_cfg["api_key"],
    openai_api_base=_cfg["base_url"],
    timeout=120
)

# --- 2. 节点逻辑实现 ---

async def _stream_text(rid: str, text: str, *, chunk_size: int = 160) -> None:
    """把整段文本切成小块推送到 SSE 队列（用于“全节点流式”）。"""
    if not rid or not text:
        return
    s = str(text)
    if not s:
        return
    n = max(32, int(chunk_size or 160))
    for i in range(0, len(s), n):
        try:
            await stream_publish(str(rid), s[i : i + n])
        except Exception:
            # 流式仅用于体验增强，不应影响主流程
            return


def _extract_ohlcv_records_from_tool_json(s: str):
    """从 get_market_data 返回的 JSON 数组字符串解析 OHLCV 列表；失败返回 None。"""
    if not s or not isinstance(s, str):
        return None
    t = s.strip()
    if not t.startswith("["):
        return None
    try:
        j = json.loads(t)
    except Exception:
        return None
    if not isinstance(j, list) or not j or not isinstance(j[0], dict):
        return None
    if "close" not in j[0] and "Close" not in j[0]:
        return None
    return j


def _intent_should_force_knowledge_base(q: str) -> bool:
    """财报/致股东/年报类问题强制走知识库，避免 LLM 意图分类误判为 chat 导致不检索。"""
    if not (q and str(q).strip()):
        return False
    s = str(q).strip()
    if re.search(r"致股东|全域增量|董事长致辞|公开信", s):
        return True
    if re.search(r"年度报告|年度報告|季报|中报|半年报|财报", s):
        return True
    if re.search(r"管理层讨论|MD&A|主要会计数据|财务指标", s, re.I):
        return True
    if "知识库" in s and re.search(r"根据|参考|上传|文档", s):
        return True
    return False


def _extract_negative_news_subject(q: str) -> Optional[str]:
    """从“茅台有没有相关负面新闻”这类问句里提取标的简称。"""
    if not q or not str(q).strip():
        return None
    s = str(q).strip()
    s = re.sub(r"[？?。！!，,、；;：:]", " ", s)
    m = re.search(r"(.+?)(?:有没有|是否有|有无|近期有无|最近有无|最近有没有)", s)
    if m:
        subject = m.group(1).strip()
        return subject or None
    return None


def _is_negative_news_query(q: str) -> bool:
    """负面新闻问法走稳定直连，避免模型切换后工具选择漂移。"""
    if not q or not str(q).strip():
        return False
    s = str(q).strip()
    has_news = bool(re.search(r"新闻|消息|资讯|舆情|报道", s))
    has_negative = bool(re.search(r"负面|利空|暴雷|风险事件|处罚|监管|调查|诉讼|风波", s))
    return has_news and has_negative


# 上一条 AI 是否在征求用户下一步（用于多轮确认）；勿写死在单两处字符串，避免改文案即失效
_GUIDANCE_MARKERS = (
    "是否需要",
    "要不要",
    "是否要我",
    "要不要我",
    "是否继续为您",
    "是否帮您",
)


def _last_ai_looks_like_guidance(last_ai_msg: str) -> bool:
    if not (last_ai_msg and str(last_ai_msg).strip()):
        return False
    return any(m in last_ai_msg for m in _GUIDANCE_MARKERS)


def _intent_rule_full_research(user_query: str) -> bool:
    """
    规则优先：明显「要写可交付投研报告 + 已点名标的」时不必依赖模型拼写。
    避免模型把「分析形势 + 撰写投资报告」误判为 chat，或输出 full research（空格）导致解析失败。
    """
    q = (user_query or "").strip()
    if not q:
        return False
    wants_written_report = bool(
        re.search(
            r"(撰写|生成|写|编制|起草|整理|输出|做|帮忙写|帮助写).{0,20}"
            r"(投资报告|研究报告|调研报告|深度报告|投研报告|研报|完整研报|投资研报)",
            q,
        )
        or re.search(
            r"(投资报告|研究报告|调研报告|深度报告|投研报告|研报).{0,12}(撰写|生成|写|编制|起草)",
            q,
        )
    )
    if not wants_written_report:
        return False
    # 六位证券代码
    if re.search(r"\b\d{6}\b", q):
        return True
    # 连续 2～8 个汉字且不像功能词/报告词本身，视为可能的公司简称（如 比亚迪、宁德时代）
    _not_company = frozenset(
        {
            "帮我", "谢谢", "请问", "能否", "麻烦", "想要", "需要", "请你", "帮忙",
            "分析", "形势", "一下", "最近", "近期", "目前", "现在", "怎么", "如何",
            "投资报告", "研究报告", "调研报告", "深度报告", "投研报告", "研报", "有限公司",
        }
    )
    for m in re.finditer(r"[\u4e00-\u9fff]{2,8}", q):
        seg = m.group(0)
        if seg in _not_company:
            continue
        if 2 <= len(seg) <= 8:
            return True
    return False


def _intent_binary_classification_prompt(user_query: str) -> str:
    """顶层意图：仅区分「完整研报流水线」与「先走对话路由」。"""
    return f"""
    你是意图分类器。只输出一个英文单词：full_research 或 chat。不要解释、不要标点、不要换行、单词内不要用空格（必须写 full_research 连在一起）。

    用户问题：{user_query}

    【只输出其一】
    - full_research ：用户要**可交付的投资/投研报告或深度研究报告**（不论是否写「系统性」「多章节」），且问题里**已经出现**具体公司名称或 6 位证券代码；例如同时出现「比亚迪」与「撰写/投资报告」「研报」等。
    - chat ：凡不属于上一类的全部情况。

    【硬性规则】
    - 用户只说「给我研报」「写一份研报」但**没有任何公司名或 6 位代码** → 必须输出 chat。
    - 仅问「某股票怎么样」「是否值得买」「分析下走势」且**没有**要写报告/研报/投资报告等表述 → 输出 chat。
    - 只要同时满足：（1）要写报告/研报/投资报告等；（2）有明确公司名或股票代码 → 必须输出 full_research。
    """


def _chat_router_prompt(user_query: str, use_kb: bool) -> str:
    kb_line = (
        "知识库检索：已开启。若必须引用用户上传的 PDF/年报/文档片段才能答，输出 NEED_KNOWLEDGE。"
        if use_kb
        else "知识库检索：已关闭。不要输出 NEED_KNOWLEDGE；若需要文档只能输出 CHAT_ONLY 并说明无法检索上传文档。"
    )
    return f"""你是分流模块。根据用户**最新一句**问题，只输出下面三个英文单词之一，不要其它文字：

用户问题：{user_query}

{kb_line}

【输出其一】
- CHAT_ONLY ：纯闲聊、一般观点讨论、投资理念、无需实时行情/新闻/外部接口即可回答；或知识库已关且问题与上传文档无关。
- NEED_TOOLS ：需要调用外部技能（行情、东财、新闻、宏观快照、专利护城河、基本面数据等）才能答好。
- NEED_KNOWLEDGE ：仅在知识库开启时可选；问题明显依赖用户上传的财报/年报/内部文档中的表述或表格。

【示例】
- 「你好」→ CHAT_ONLY
- 「比亚迪最近负面新闻有哪些」→ NEED_TOOLS
- 「根据年报管理层讨论，公司海外收入占比」且知识库开 → NEED_KNOWLEDGE
"""


async def intent_classifier_node(state: AgentState):
    """【0. 意图分类器】仅区分：完整研报流水线 vs 对话入口（知识库/工具由 chat_agent 再分流）。"""
    print("--- [Intent Classifier] 正在分析用户意图 ---")
    rid = state.get("request_id")

    user_query = state["messages"][-1].content if state["messages"] else ""
    use_kb = bool(state.get("use_knowledge_retrieval", True))

    if bool(state.get("force_knowledge_agent")):
        print("--- [Intent] force_knowledge_agent：进入 chat_agent（由其转知识库）---")
        return {"intent_type": "chat", "next_node": "chat_agent"}

    if not use_kb:
        print("--- [Intent] 知识库检索已关闭；非研报问题将进入 chat_agent ---")

    # 检查是否是用户对引导问题的回复
    if len(state["messages"]) > 1:
        last_ai_msg = None
        for msg in reversed(state["messages"][:-1]):
            if msg.type == "ai":
                last_ai_msg = msg.content
                break
        
        # 如果上一条 AI 消息包含引导问题
        if last_ai_msg and _last_ai_looks_like_guidance(last_ai_msg):
            # 检查用户回复是肯定还是否定
            positive_keywords = ["是", "好", "要", "需要", "可以", "行", "对", "嗯", "yes", "ok"]
            negative_keywords = ["不", "否", "不用", "不要", "算了", "no"]
            
            user_lower = user_query.lower()
            is_positive = any(kw in user_lower for kw in positive_keywords)
            is_negative = any(kw in user_lower for kw in negative_keywords)
            
            if is_positive and not is_negative:
                # 用户同意，检查是调研数据还是生成研报
                print(f"[Intent Debug] 上一条AI消息: {last_ai_msg[:100]}...")
                
                # 优先检查"完整的投资分析研报"（data_scout 的引导语）
                if "完整的投资分析研报" in last_ai_msg or "数据已获取完成" in last_ai_msg:
                    print("--- [Intent] 用户同意生成完整研报，启动完整流程 ---")
                    # 保留之前获取的 raw_data（如果有的话）
                    return {
                        "intent_type": "full_research", 
                        "next_node": "supervisor",
                        "raw_data": state.get("raw_data")  # 保留已有数据
                    }
                elif "调研" in last_ai_msg or "股市数据" in last_ai_msg:
                    print("--- [Intent] 用户同意调研数据，启动数据获取 ---")
                    return {"intent_type": "data_research", "next_node": "data_scout"}
                else:
                    print(f"[Intent Warning] 检测到肯定回复，但无法匹配引导类型，last_ai_msg: {last_ai_msg[:200]}")
                    # 默认进入对话模式
                    return {"intent_type": "chat", "next_node": "chat_agent"}
            elif is_negative:
                print("--- [Intent] 用户拒绝，结束对话 ---")
                return {"intent_type": "declined", "next_node": "end"}
    
    # 极短寒暄：跳过 LLM，减少一轮 RTT
    q_strip = (user_query or "").strip()
    if len(q_strip) <= 16 and re.match(
        r"^(你好|您好|hi|hello|哈喽|在吗|在么|谢谢|多谢|再见|拜拜)[!！。.…\s]*$",
        q_strip,
        re.I,
    ):
        print("--- [Intent] 短寒暄启发式 → chat_agent（跳过分类模型）---")
        return {"intent_type": "chat", "next_node": "chat_agent"}

    if _intent_rule_full_research(user_query):
        print("--- [Intent] 规则命中（撰写类报告 + 标的）→ supervisor ---")
        return {"intent_type": "full_research", "next_node": "supervisor"}

    classification_prompt = _intent_binary_classification_prompt(user_query)

    try:
        async with aperf_block(
            "llm.intent_classifier.ainvoke",
            rid=rid,
            meta={"model": _cfg.get("model_chat"), "chars": len(classification_prompt)},
        ):
            response = await fast_chat_llm.ainvoke([HumanMessage(content=classification_prompt)])
        intent = (response.content or "").strip().lower()
        # 兼容模型输出 full research、FULL_RESEARCH、研报等
        normalized = re.sub(r"[\s\-]+", "_", intent)
        is_full = "full_research" in normalized or bool(
            re.search(r"full_?research|research_?full", normalized)
        )

        if is_full:
            print("--- [Intent] 完整研报流水线 → supervisor ---")
            return {"intent_type": "full_research", "next_node": "supervisor"}
        print("--- [Intent] 非研报 → chat_agent（由其决定知识库/工具/纯聊）---")
        return {"intent_type": "chat", "next_node": "chat_agent"}
    except Exception as e:
        print(f"!!! Intent Classifier 异常: {str(e)}，默认进入 chat_agent ---")
        return {"intent_type": "chat", "next_node": "chat_agent"}


async def knowledge_agent_node(state: AgentState):
    """【知识库问答节点】基于知识库回答问题"""
    rid = state.get("request_id")
    if not state.get("use_knowledge_retrieval", True):
        print("--- [Knowledge Agent] 已跳过（未启用知识库检索）---")
        return {
            "messages": [
                AIMessage(
                    content="当前已关闭「知识库检索」，未查询上传文档。请在页面上打开该开关后再提问档内问题。"
                )
            ],
            "next_node": "end",
        }

    print("--- [Knowledge Agent] 正在基于知识库回答问题 ---")

    from app.core.cot_answer import extract_answer_from_cot
    from app.services.knowledge import kb_context_year_preamble, query_knowledge_base
    
    user_query = state["messages"][-1].content if state["messages"] else ""
    knowledge_base_name = state.get("knowledge_base_name", None)  # None 表示搜索所有知识库
    kb_requested = knowledge_base_name
    if getattr(settings, "KB_CHAT_SEARCH_ALL_IF_DEFAULT", True):
        raw_kb = (knowledge_base_name or "").strip().lower()
        if not raw_kb or raw_kb == "default":
            knowledge_base_name = None
            print(
                "[Knowledge Agent] KB_CHAT_SEARCH_ALL_IF_DEFAULT：知识库为 default/空，改为全库检索"
            )

    share_letter_q = bool(
        re.search(r"致股东|全域增量|董事长致辞|公开信", user_query or "")
    )
    strategic_framework_q = bool(
        re.search(r"三大战略|四大创新|战略方向|创新体系", user_query or "")
    )

    print(f"[Knowledge Agent] 用户问题: {user_query}")
    print(
        f"[Knowledge Agent] 目标知识库: {knowledge_base_name if knowledge_base_name else '全部知识库'}"
        f"（请求参数: {kb_requested!r}）"
    )

    # 1. 从知识库检索（条数与 RAGAS/黄金集一致，避免只取 3 条时全是封面/附注而缺致股东正文）
    try:
        chat_top_k = int(getattr(settings, "KB_CHAT_TOP_K", 8) or 8)
        chat_top_k = max(3, min(20, chat_top_k))
        if share_letter_q or strategic_framework_q:
            chat_top_k = min(20, chat_top_k + 4)
        print(f"[Knowledge Agent] 开始调用 query_knowledge_base (top_k={chat_top_k})...")
        async with aperf_block(
            "knowledge.query_knowledge_base",
            rid=rid,
            meta={"kb": knowledge_base_name or "ALL", "top_k": chat_top_k},
        ):
            kb_results = await query_knowledge_base(
                user_query, knowledge_base_name, top_k=chat_top_k
            )
        if (
            not kb_results
            and kb_requested
            and str(kb_requested).strip().lower() == "default"
            and not getattr(settings, "KB_CHAT_SEARCH_ALL_IF_DEFAULT", True)
        ):
            print(
                "[Knowledge Agent] 在知识库「default」无结果，回退为全库检索（请确认文档是否在命名库如「宁德时代」下）"
            )
            kb_results = await query_knowledge_base(
                user_query, None, top_k=chat_top_k
            )
        if share_letter_q and kb_results:
            def _share_letter_sort_key(d):
                sec = (d.get("section") or "").strip().lower()
                is_cover = sec == "cover_toc"
                sim = float(d.get("similarity") or 0.0)
                return (0 if is_cover else 1, -sim)

            kb_results = sorted(kb_results, key=_share_letter_sort_key)
        elif strategic_framework_q and kb_results:
            def _strategic_sort_key(d):
                sec = (d.get("section") or "").strip().lower()
                tier = 0 if sec in ("md_a", "other") else (1 if sec == "notes" else 2)
                sim = float(d.get("similarity") or 0.0)
                return (tier, -sim)

            kb_results = sorted(kb_results, key=_strategic_sort_key)
        print(f"[Knowledge Agent] query_knowledge_base 返回结果数: {len(kb_results)}")
        parts = []
        for doc in kb_results:
            c = (doc.get("content") or "").strip()
            if not c:
                continue
            fn = doc.get("filename") or ""
            sec = doc.get("section") or ""
            fy = doc.get("fiscal_year")
            meta = []
            if fn:
                meta.append(fn)
            if sec:
                meta.append(f"章节:{sec}")
            if fy is not None:
                meta.append(f"报告期:{fy}")
            head = "[" + "][".join(meta) + "]" if meta else ""
            parts.append(f"{head}\n{c}" if head else c)
        preamble = kb_context_year_preamble(kb_results)
        context = preamble + "\n\n".join(parts)
        
        if not context.strip():
            context = "（知识库中未找到相关内容）"
            print("--- [Knowledge Agent] 知识库无相关内容 ---")
        else:
            print(f"--- [Knowledge Agent] 检索到 {len(kb_results)} 条相关文档，总字符数: {len(context)} ---")
            print(f"[Knowledge Agent] 上下文预览: {context[:200]}...")
    except Exception as e:
        print(f"!!! Knowledge Agent 检索失败: {str(e)} ---")
        import traceback
        traceback.print_exc()
        context = "（知识库检索失败）"
    
    # 2. 使用 LLM 基于知识库内容回答（启用流式，但仅向前端推送 <answer> 部分）
    pure_llm = ChatOpenAI(
        model=_cfg["model_chat"],
        openai_api_key=_cfg["api_key"],
        openai_api_base=_cfg["base_url"],
        timeout=120,
        max_tokens=2048,
        streaming=True,
    )
    
    system_message = SystemMessage(content=f"""
    你是 FinSight AI，一个专业的金融投资分析助手。

    【当前任务】:
    仅根据下方【知识库内容】作答，不要凭常识编造；若片段中已有相关表述，必须引用并归纳，不得声称「报告中未提供」「未包含该章节」。

    【作答流程】（必须遵守，面向用户的最终展示只需简洁结论）：
    1. 搜寻：通读下方所有片段（不限先后顺序），查找与用户问题直接相关的数据与表述。
    2. 引述：在 <thinking> 中写出你找到的原文要点或具体数值（可简要）；某项缺失则写「未找到」。
    3. 回答：在 <answer> 中仅用上述引述范围内的信息作答，中文简洁；勿在 <answer> 中复述长篇推理。

    【知识库内容】:
    {context}

    【片段说明】:
    - 每段前缀 [文件名][章节:xxx] 中，章节 cover_toc 表示封面、目录及「致股东的信」等开篇段落，正文里可能出现「全域增量」「应用场景」等表述，即使没有逐字出现「致股东的信」标题也要视为有效依据。
    - 若多段内容相关，请综合提炼，优先回答用户问的具体点（如应用场景、数据、风险对策等）。

    【回答要求】:
    1. 逐条对照用户问题，用片段中的原意作答；可列举要点，并注明来自年报表述（不必冗长）。
    2. 仅当所有片段与用户问题明显无关、且无任何可关联句时，才可说明「当前检索片段未覆盖该问题」，并简要建议补充哪类章节；禁止在片段实际含有「全域增量」「商用车」「船舶」「储能」等相关内容时否认存在。
    3. 若问「三大战略方向」「四大创新体系」等**固定列表**，必须严格采用片段中的分项名称与层次；禁止把封面/零碳宣传里的「经营导向」「数智化、全球化、低碳化」等**替代**为「三大战略方向」的正式表述，除非片段明确如此定义。
    4. 回答要专业、准确、有条理；不要生成完整研报。
    5. 若片段中出现多个会计年度或多张同类表，只采纳与用户问题年份一致的表；问题未写明年份时，优先采用片段中最新报告期数据，并在回答中写明依据的报告期。
    6. 毛利率、净利率、营业收入、同比增速等为不同指标：分产品/主营业务毛利率须来自「营业收入及营业成本」等分部表对应行，勿把「主要会计数据」里的营收同比等数字误当作分业务毛利率。
    7. 若用户对比「动力电池系统」与「储能电池系统」等分项毛利率：必须先在同一分部表中找到各业务名称对应的「毛利率」列数值，按表抄写后再下结论；片段未出现的年份不得写入答案。
    8. 若上文【检索元数据】已列出报告期集合，则答案中的年份与表格列必须与该集合及「本期列」规则一致；**禁止**写集合外的年份（例如元数据仅有 2025 却写 2023 年报）。
    9. 只回答问题本身，不要添加推销式收尾、引导性问题或「要不要帮您…」类话术；语气自然、收束干净。
    """)
    
    full_raw = ""
    async with aperf_block(
        "llm.knowledge_answer.astream.total",
        rid=rid,
        meta={"model": _cfg.get("model_chat"), "ctx_chars": len(system_message.content or "")},
    ):
        async for chunk in pure_llm.astream(
            [
                system_message,
                HumanMessage(
                    content=(
                        f"{user_query}\n\n"
                        "请按【作答流程】输出：先 <thinking> 再 <answer>；"
                        "<answer> 内给用户的最终回复须简洁完整。"
                    )
                ),
            ]
        ):
            if chunk.content:
                full_raw += chunk.content

    raw = (full_raw or "").strip()
    out = extract_answer_from_cot(raw)
    if raw and out != raw:
        print(
            f"[Knowledge Agent] 已解析 <answer>，展示给用户长度={len(out)} "
            f"（原始含 thinking 长度={len(raw)}）"
        )
    guided_response = AIMessage(content=out)
    # 只把最终答案流式推送，避免暴露 thinking
    try:
        await _stream_text(str(rid or ""), out)
    except Exception:
        pass
    
    print(f"--- [Knowledge Agent] 回复完成，长度: {len(out)} 字 ---")
    
    return {
        "messages": [guided_response],
        "streamed_response": True,
        "next_node": "end"  # 等待用户回复
    }


def _parse_chat_router_label(raw: str, use_kb: bool) -> str:
    """返回 chat_only | tools | knowledge"""
    t = (raw or "").strip().upper()
    if "NEED_TOOLS" in t or re.search(r"\bTOOLS\b", t):
        return "tools"
    if use_kb and ("NEED_KNOWLEDGE" in t or re.search(r"\bKNOWLEDGE\b", t)):
        return "knowledge"
    return "chat_only"


async def chat_agent_node(state: AgentState):
    """
    对话入口：先分流（知识库 / 外部技能 / 纯聊），再按需生成回复。
    不再由意图分类器直连 knowledge_agent / tool_assistant。
    """
    rid = state.get("request_id")
    user_query = state["messages"][-1].content if state.get("messages") else ""
    use_kb = bool(state.get("use_knowledge_retrieval", True))

    if bool(state.get("force_knowledge_agent")) and use_kb:
        print("--- [Chat Agent] force_knowledge_agent → knowledge_agent ---")
        return {"intent_type": "knowledge_base", "next_node": "knowledge_agent"}

    if use_kb and _intent_should_force_knowledge_base(user_query):
        print("--- [Chat Agent] 规则（致股东/年报/财报表述）→ knowledge_agent ---")
        return {"intent_type": "knowledge_base", "next_node": "knowledge_agent"}

    if not use_kb:
        q = user_query or ""
        # Tool-gating：宏观/专利话题不等于必须拉数据。
        # - 概念/原理/入门类：优先纯聊解释
        # - 明确要“最新数值/快照/趋势/数据”：再走工具
        has_macro_or_patent_kw = bool(
            re.search(
                r"CPI|LPR|国债|收益率|宏观|水位线|通胀|利率|专利|护城河|技术壁垒|权利要求",
                q,
                re.I,
            )
        )
        wants_concept_explain = bool(
            re.search(
                r"解释|是什么|啥是|含义|概念|原理|入门|科普|区别|怎么理解|如何理解|举例|通俗|简单说|讲讲",
                q,
                re.I,
            )
        )
        wants_latest_data = bool(
            re.search(
                r"最新|当前|今天|现在|多少|数值|数据|快照|水位线|同比|环比|走势|趋势|图表|更新|利率是多少|cpi是多少",
                q,
                re.I,
            )
        )
        if has_macro_or_patent_kw and wants_latest_data and not wants_concept_explain:
            print("--- [Chat Agent] 规则（宏观/专利且要数据/快照）→ tool_assistant ---")
            return {"intent_type": "tool_assistant", "next_node": "tool_assistant"}

    if _is_negative_news_query(user_query or ""):
        print("--- [Chat Agent] 规则（负面新闻）→ tool_assistant ---")
        return {"intent_type": "tool_assistant", "next_node": "tool_assistant"}

    try:
        prompt = _chat_router_prompt(user_query, use_kb)
        async with aperf_block(
            "llm.chat_router.ainvoke",
            rid=rid,
            meta={"model": _cfg.get("model_chat"), "chars": len(prompt)},
        ):
            r_route = await fast_chat_llm.ainvoke([HumanMessage(content=prompt)])
        route = _parse_chat_router_label(r_route.content or "", use_kb)
    except Exception as e:
        print(f"!!! [Chat Agent] 路由模型异常，默认纯聊: {e}")
        route = "chat_only"

    if route == "tools":
        print("--- [Chat Agent] 路由 → tool_assistant ---")
        return {"intent_type": "tool_assistant", "next_node": "tool_assistant"}
    if route == "knowledge":
        print("--- [Chat Agent] 路由 → knowledge_agent ---")
        return {"intent_type": "knowledge_base", "next_node": "knowledge_agent"}

    print("--- [Chat Agent] 纯对话生成 ---")
    pure_chat_llm = ChatOpenAI(
        model=_cfg["model_chat"],
        openai_api_key=_cfg["api_key"],
        openai_api_base=_cfg["base_url"],
        timeout=60,
        streaming=True,
    )
    system_message = SystemMessage(content=agent_store.system_prompt_for("chat_agent"))
    messages_with_system = [system_message] + list(state["messages"])
    full_content = ""
    async with aperf_block(
        "llm.chat_agent.astream.total",
        rid=rid,
        meta={"model": _cfg.get("model_chat")},
    ):
        async for chunk in pure_chat_llm.astream(messages_with_system):
            if chunk.content:
                try:
                    await stream_publish(str(rid or ""), str(chunk.content))
                except Exception:
                    pass
                full_content += chunk.content
    response = AIMessage(content=full_content)
    print(f"--- [Chat Agent] 回复完成（流式），长度: {len(full_content or '')} 字 ---")
    return {
        "messages": [response],
        "intent_type": "chat",
        "streamed_response": True,
        "next_node": "end",
    }


async def supervisor_node(state: AgentState):
    """【1. 主管】按流水线状态确定性路由（不再依赖 LLM 解析单词，避免空输出→end→前端无字）。"""
    print("--- [Supervisor] 正在规划任务流水线 ---")

    has_raw_data = market_data_gathered(state.get("raw_data"))
    has_quant_results = quant_stage_done(state.get("quant_results"))
    has_risk_audit = bool(state.get("risk_audit_completed"))

    clean_target = supervisor_next_required(state)
    print(
        f"--- [Supervisor] 确定性 next_node={clean_target} "
        f"(raw={has_raw_data}, quant={has_quant_results}, risk_audit={has_risk_audit}) ---"
    )
    return {"next_node": clean_target}


async def data_scout_node(state: AgentState):
    """【2. 侦察兵】获取股市数据后询问是否生成研报"""
    print("--- [Worker] Data Scout 正在请求外部数据 ---")
    rid = state.get("request_id")

    user_text = ""
    for msg in reversed(state.get("messages", [])):
        if getattr(msg, "type", None) == "human":
            user_text = getattr(msg, "content", "") or ""
            break

    code_6 = None
    try:
        async with aperf_block(
            "tool.eastmoney_resolve_a_share_code",
            rid=rid,
            meta={"chars": len(user_text or "")},
        ):
            code_6 = await tool_registry.execute_tool_by_name(
                "eastmoney_resolve_a_share_code", {"text": user_text}
            )
    except Exception:
        code_6 = None

    blocks: list[str] = []
    ohlcv_records = None
    errors: list[str] = []
    md_ok = False
    fd_ok = False
    snapshot_struct: dict | None = None
    # A 股：不依赖模型是否选对工具，直接走国内源（AKShare/东财）+ 后续可合并新闻
    if code_6:
        print(f"--- [Data Scout] 检测到 A 股代码 {code_6}，强制拉取国内源行情与简况 ---")
        try:
            async with aperf_block(
                "tool.eastmoney_get_daily_kline",
                rid=rid,
                meta={"code_6": code_6, "days": 20},
            ):
                md = await tool_registry.execute_tool_by_name(
                    "eastmoney_get_daily_kline", {"code_6": code_6, "days": 20}
                )
            blocks.append(f"【日线行情·国内数据源优先】\n{md}")
            parsed_ohlcv = _extract_ohlcv_records_from_tool_json(md)
            if parsed_ohlcv:
                ohlcv_records = parsed_ohlcv
                md_ok = True
            else:
                # 工具可能返回 {"status":"error"...} 之类字符串：不抛异常但也不可用
                msg = "【日线行情】返回不可解析/非 OHLCV 数据（可能为 error JSON）"
                errors.append(msg)
        except Exception as e:
            msg = f"【日线行情】拉取异常: {e}"
            blocks.append(msg)
            errors.append(msg)
        try:
            async with aperf_block(
                "tool.eastmoney_get_company_snapshot",
                rid=rid,
                meta={"code_6": code_6},
            ):
                fd = await tool_registry.execute_tool_by_name(
                    "eastmoney_get_company_snapshot", {"code_6": code_6}
                )
            blocks.append(f"【个股简况·国内数据源优先】\n{fd}")
            # 解析 status=error 的返回，避免把错误当“成功”
            try:
                j = json.loads(fd) if isinstance(fd, str) else fd
            except Exception:
                j = None
            if isinstance(j, dict) and str(j.get("status") or "").lower() == "error":
                msg = f"【个股简况】返回错误: {j.get('message') or j.get('error') or 'unknown'}"
                errors.append(msg)
            else:
                fd_ok = True
                snapshot_struct = j if isinstance(j, dict) else None
        except Exception as e:
            msg = f"【个股简况】拉取异常: {e}"
            blocks.append(msg)
            errors.append(msg)

    # 性能优化：若已识别 A 股且已拿到“关键数据”（日K+快照），在完整研报流程中无需再让 LLM 反复决定工具调用。
    # 你之前的 PERF 日志显示 data_scout 的 LLM loop 可能单轮 >30s；这里直接收敛能显著提速。
    intent_type = state.get("intent_type")
    if intent_type == "full_research" and code_6 and blocks and (md_ok or fd_ok):
        market_info = "\n\n".join(blocks)

        def _raw_data_payload_fast():
            d = {"status": "success", "data": market_info}
            if ohlcv_records:
                d["ohlcv_records"] = ohlcv_records
            if code_6:
                d["resolved_a_share_code"] = code_6
            if snapshot_struct:
                d["company_snapshot"] = snapshot_struct
            if errors:
                d["warnings"] = errors
            return d

        return {
            "messages": [AIMessage(content="数据已获取完成，进入下一阶段。")],
            "raw_data": _raw_data_payload_fast(),
            "next_node": "supervisor",
        }

    # 若研报流程下关键外部数据全部失败：直接结束本轮，提示用户重试，避免下游节点基于空数据“编造示例行情”
    if intent_type == "full_research" and code_6 and (not md_ok) and (not fd_ok):
        return {
            "messages": [
                AIMessage(
                    content=(
                        "行情/个股简况接口本轮请求失败（连接被断开），为避免基于空数据生成错误报告，已中止本轮研报流程。"
                        "请稍后重试，或检查网络/代理后再试。"
                    )
                )
            ],
            "raw_data": {
                "status": "error",
                "data": "未获取到有效数据",
                "resolved_a_share_code": code_6,
                "errors": errors,
            },
            "next_node": "end",
        }

    bound_tools = agent_store.tools_for("data_scout")
    llm = ChatOpenAI(
        model=_cfg["model_chat"],
        openai_api_key=_cfg["api_key"],
        openai_api_base=_cfg["base_url"],
        timeout=60,
    ).bind_tools(bound_tools)

    # ToolNode 风格执行循环：LLM 决定调用工具 → 执行 → 写回 ToolMessage → 再让 LLM 决策
    # 说明：Data Scout 节点主要用途是“拿到原始数据”；最终是否生成研报由 supervisor/后续节点决定。
    tool_outputs: list[dict] = []
    loop_messages = [SystemMessage(content=agent_store.system_prompt_for("data_scout"))] + list(
        state["messages"]
    )
    # 非 A 股或未命中强制拉取时，允许 LLM 自行决策；但默认减少轮数，避免长尾卡顿
    max_iters = 2 if not code_6 else 1
    # 去重/限流（仅本次请求内生效，避免重复打相同外部接口）
    max_total_tool_calls = 8
    max_calls_per_tool = 3
    tool_timeout_s = 25
    total_tool_calls = 0
    tool_call_counts: dict[str, int] = {}
    # key = (tool_name, normalized_args_json) -> ToolMessage.content（字符串）
    call_cache: dict[tuple[str, str], str] = {}
    # 特判：日K拉取可复用更长 days 的结果
    # key = (tool_name, code_6) -> (days, content_str)
    kline_cache: dict[tuple[str, str], tuple[int, str]] = {}

    def _norm_args_for_key(a: dict) -> str:
        try:
            return json.dumps(a or {}, ensure_ascii=False, sort_keys=True, default=str)
        except Exception:
            return str(a)

    for _ in range(max_iters):
        async with aperf_block(
            "llm.data_scout.loop.ainvoke",
            rid=rid,
            meta={"iter": total_tool_calls, "msgs": len(loop_messages)},
        ):
            response = await llm.ainvoke(loop_messages)
        tool_calls = getattr(response, "tool_calls", None) or []
        if not tool_calls:
            break
        # 先把本轮 AIMessage（含 tool_calls）加入上下文，再追加各工具的 ToolMessage
        loop_messages.append(response)

        for tc in tool_calls:
            if isinstance(tc, dict):
                tname = tc.get("name")
                targs = tc.get("args") or {}
                if not targs and tc.get("arguments"):
                    try:
                        raw_a = tc["arguments"]
                        targs = json.loads(raw_a) if isinstance(raw_a, str) else (raw_a or {})
                    except Exception:
                        targs = {}
                tc_id = tc.get("id") or tname or "tool_call"
            else:
                tname = getattr(tc, "name", None)
                targs = getattr(tc, "args", None) or {}
                tc_id = getattr(tc, "id", None) or tname or "tool_call"

            if not tname:
                continue

            # 限流：总次数 + 单工具次数
            tname_s = str(tname)
            if total_tool_calls >= max_total_tool_calls:
                msg = f"tool_skipped_rate_limit: total_tool_calls>={max_total_tool_calls}"
                print(f"[Data Scout] {msg} name={tname_s}")
                loop_messages.append(ToolMessage(tool_call_id=str(tc_id), content=msg))
                tool_outputs.append({"name": tname_s, "args": dict(targs or {}), "skipped": msg})
                continue
            tool_call_counts[tname_s] = tool_call_counts.get(tname_s, 0) + 1
            if tool_call_counts[tname_s] > max_calls_per_tool:
                msg = f"tool_skipped_rate_limit: {tname_s} calls>{max_calls_per_tool}"
                print(f"[Data Scout] {msg}")
                loop_messages.append(ToolMessage(tool_call_id=str(tc_id), content=msg))
                tool_outputs.append({"name": tname_s, "args": dict(targs or {}), "skipped": msg})
                continue

            # 去重：相同 name+args 直接复用缓存内容
            args_dict = dict(targs or {})
            key = (tname_s, _norm_args_for_key(args_dict))
            if key in call_cache:
                cached = call_cache[key]
                print(f"[Data Scout] tool_dedup_hit name={tname_s} args={args_dict}")
                loop_messages.append(ToolMessage(tool_call_id=str(tc_id), content=cached))
                tool_outputs.append({"name": tname_s, "args": args_dict, "dedup": True, "output": cached})
                continue

            # 智能复用：eastmoney 日K 若已有更长 days，可截断复用
            if tname_s == "eastmoney_get_daily_kline":
                try:
                    code = str(args_dict.get("code_6") or "").strip()
                    days_req = int(args_dict.get("days") or 20)
                except Exception:
                    code, days_req = "", 20
                if code:
                    kkey = (tname_s, code)
                    if kkey in kline_cache:
                        days_have, content_have = kline_cache[kkey]
                        if days_have >= days_req:
                            try:
                                arr = json.loads(content_have) if content_have.strip().startswith("[") else []
                                if isinstance(arr, list) and arr:
                                    content = json.dumps(arr[-days_req:], ensure_ascii=False, default=str)
                                else:
                                    content = content_have
                            except Exception:
                                content = content_have
                            print(
                                f"[Data Scout] tool_kline_reuse code={code} have_days={days_have} req_days={days_req}"
                            )
                            call_cache[key] = content
                            loop_messages.append(ToolMessage(tool_call_id=str(tc_id), content=content))
                            tool_outputs.append({"name": tname_s, "args": args_dict, "dedup": True, "output": content})
                            continue

            try:
                total_tool_calls += 1
                async with aperf_block(
                    "tool.execute",
                    rid=rid,
                    meta={"name": tname_s, "timeout_s": tool_timeout_s},
                ):
                    out = await asyncio.wait_for(
                        tool_registry.execute_tool_by_name(tname_s, args_dict),
                        timeout=tool_timeout_s,
                    )
                # StructuredTool 通常返回字符串/JSON；ToolMessage content 需要字符串
                content = out if isinstance(out, str) else json.dumps(out, ensure_ascii=False, default=str)
                tool_outputs.append({"name": tname_s, "args": args_dict, "output": out})
                call_cache[key] = content
                if tname_s == "eastmoney_get_daily_kline":
                    try:
                        code = str(args_dict.get("code_6") or "").strip()
                        days_req = int(args_dict.get("days") or 20)
                        if code:
                            prev = kline_cache.get((tname_s, code))
                            if prev is None or prev[0] < days_req:
                                kline_cache[(tname_s, code)] = (days_req, content)
                    except Exception:
                        pass
                loop_messages.append(ToolMessage(tool_call_id=str(tc_id), content=content))
            except Exception as e:
                err = f"tool_execute_error: {e}"
                tool_outputs.append({"name": tname_s, "args": args_dict, "error": str(e)})
                loop_messages.append(ToolMessage(tool_call_id=str(tc_id), content=err))

    # 把 tool_outputs 放入 raw_data，便于下游节点（news_summarizer / quant_analyst）使用
    if tool_outputs:
        blocks.append("【Skill/Tool 调用结果汇总】\n" + json.dumps(tool_outputs, ensure_ascii=False, default=str))
        # 尝试从工具输出里抽出 OHLCV 记录（如果有）
        for item in tool_outputs:
            if item.get("name") in ("eastmoney_get_daily_kline", "get_market_data") and not ohlcv_records:
                out = item.get("output")
                if isinstance(out, str):
                    ohlcv_records = _extract_ohlcv_records_from_tool_json(out) or ohlcv_records

    market_info = "\n\n".join(blocks) if blocks else "未获取到有效数据"

    def _raw_data_payload():
        d = {"status": "success", "data": market_info}
        if ohlcv_records:
            d["ohlcv_records"] = ohlcv_records
        if tool_outputs:
            d["tool_outputs"] = tool_outputs
        if code_6:
            d["resolved_a_share_code"] = code_6
        return d

    # 1）独立数据调研意图：仅输出客观摘要，不追加引导性问题
    if intent_type == "data_research":
        pure_llm = ChatOpenAI(
            model=_cfg["model_chat"],
            openai_api_key=_cfg["api_key"],
            openai_api_base=_cfg["base_url"],
            timeout=60,
            streaming=True,
        )

        summary_prompt = f"""
        请用 3～6 句中文，客观总结以下股市/市场数据的关键信息（价格、涨跌幅、量能、重要基本面字段等）。
        不要添加「要不要」「是否需要我帮您」等引导语或推销式结尾。

        数据：
        {market_info}
        """

        full = ""
        async with aperf_block(
            "llm.data_scout.summary.astream.total",
            rid=rid,
            meta={"model": _cfg.get("model_chat")},
        ):
            async for chunk in pure_llm.astream([HumanMessage(content=summary_prompt)]):
                if chunk.content:
                    try:
                        await stream_publish(str(rid or ""), str(chunk.content))
                    except Exception:
                        pass
                    full += chunk.content
        summary_response = AIMessage(content=full)

        return {
            "messages": [summary_response],
            "raw_data": _raw_data_payload(),
            "streamed_response": True,
            "next_node": "end",
        }
    
    # 2）完整研报流程：必须把 next_node 显式交回给 supervisor，避免残留为 "data_scout"
    return {
        "messages": [response],
        "raw_data": _raw_data_payload(),
        "next_node": "supervisor"
    }


async def tool_assistant_node(state: AgentState):
    """
    【工具助手节点】（新分支）
    - 适用：非研报、非新闻摘要、非知识库的“数据快照/专项分析”问题
    - 行为：模型自行决定调用哪些已注册技能；拿到 tool_outputs 后整理成最终回答并结束
    """
    print("--- [Tool Assistant] 正在使用技能/工具回答 ---")
    rid = state.get("request_id")

    user_query = state["messages"][-1].content if state.get("messages") else ""
    tool_timeout_s = 25

    # 稳定直连：负面新闻类问法直接走新闻 Skill，避免 LLM 先乱调多个工具破坏模板输出
    if _is_negative_news_query(user_query):
        subject = _extract_negative_news_subject(user_query) or user_query
        print(f"--- [Tool Assistant] 命中负面新闻稳定路径: subject={subject} ---")
        tool_outputs: list[dict] = []
        try:
            async with aperf_block(
                "tool.get_financial_news",
                rid=rid,
                meta={"ticker": subject, "timeout_s": tool_timeout_s},
            ):
                news_out = await asyncio.wait_for(
                    tool_registry.execute_tool_by_name(
                        "get_financial_news",
                        {"ticker": subject, "query": "负面"},
                    ),
                    timeout=tool_timeout_s,
                )
            answer = str(news_out or "").strip() or "（未获取到可展示的新闻结果）"
            tool_outputs.append(
                {
                    "name": "get_financial_news",
                    "args": {"ticker": subject, "query": "负面"},
                    "output": news_out,
                    "forced_path": "negative_news_query",
                }
            )
        except Exception as e:
            answer = f"## get_financial_news\n\n获取失败：{e}"
            tool_outputs.append(
                {
                    "name": "get_financial_news",
                    "args": {"ticker": subject, "query": "负面"},
                    "error": str(e),
                    "forced_path": "negative_news_query",
                }
            )

        raw_data = {"status": "success", "tool_outputs": tool_outputs}
        try:
            await _stream_text(str(rid or ""), answer)
        except Exception:
            pass
        return {
            "messages": [AIMessage(content=answer)],
            "raw_data": raw_data,
            "streamed_response": True,
            "next_node": "end",
        }

    bound_tools = agent_store.tools_for("tool_assistant")
    llm = ChatOpenAI(
        model=_cfg["model_chat"],
        openai_api_key=_cfg["api_key"],
        openai_api_base=_cfg["base_url"],
        timeout=60,
    ).bind_tools(bound_tools)

    tool_outputs: list[dict] = []
    loop_messages = [SystemMessage(content=agent_store.system_prompt_for("tool_assistant"))] + list(
        state["messages"]
    )
    last_free_text: str = ""
    max_iters = 4
    max_total_tool_calls = 8
    total_tool_calls = 0
    max_calls_per_tool = 2
    tool_call_counts: dict[str, int] = {}
    call_cache: dict[tuple[str, str], str] = {}

    def _norm_args_for_key(a: dict) -> str:
        try:
            return json.dumps(a or {}, ensure_ascii=False, sort_keys=True, default=str)
        except Exception:
            return str(a)

    for _ in range(max_iters):
        async with aperf_block(
            "llm.tool_assistant.loop.ainvoke",
            rid=rid,
            meta={"msgs": len(loop_messages), "calls": total_tool_calls},
        ):
            resp = await llm.ainvoke(loop_messages)
        tool_calls = getattr(resp, "tool_calls", None) or []
        if not tool_calls:
            last_free_text = (getattr(resp, "content", "") or "").strip()
            break
        loop_messages.append(resp)

        for tc in tool_calls:
            if isinstance(tc, dict):
                tname = tc.get("name")
                targs = tc.get("args") or {}
                if not targs and tc.get("arguments"):
                    try:
                        raw_a = tc["arguments"]
                        targs = json.loads(raw_a) if isinstance(raw_a, str) else (raw_a or {})
                    except Exception:
                        targs = {}
                tc_id = tc.get("id") or tname or "tool_call"
            else:
                tname = getattr(tc, "name", None)
                targs = getattr(tc, "args", None) or {}
                tc_id = getattr(tc, "id", None) or tname or "tool_call"

            if not tname:
                continue
            if total_tool_calls >= max_total_tool_calls:
                msg = f"tool_skipped_rate_limit: total_tool_calls>={max_total_tool_calls}"
                loop_messages.append(ToolMessage(tool_call_id=str(tc_id), content=msg))
                tool_outputs.append({"name": str(tname), "args": dict(targs or {}), "skipped": msg})
                continue

            tname_s = str(tname)
            tool_call_counts[tname_s] = tool_call_counts.get(tname_s, 0) + 1
            if tool_call_counts[tname_s] > max_calls_per_tool:
                msg = f"tool_skipped_rate_limit: {tname_s} calls>{max_calls_per_tool}"
                loop_messages.append(ToolMessage(tool_call_id=str(tc_id), content=msg))
                tool_outputs.append({"name": tname_s, "args": dict(targs or {}), "skipped": msg})
                continue
            args_dict = dict(targs or {})
            key = (tname_s, _norm_args_for_key(args_dict))
            if key in call_cache:
                cached = call_cache[key]
                loop_messages.append(ToolMessage(tool_call_id=str(tc_id), content=cached))
                tool_outputs.append({"name": tname_s, "args": args_dict, "dedup": True, "output": cached})
                continue

            total_tool_calls += 1
            try:
                async with aperf_block(
                    "tool.execute",
                    rid=rid,
                    meta={"name": tname_s, "timeout_s": tool_timeout_s},
                ):
                    out = await asyncio.wait_for(
                        tool_registry.execute_tool_by_name(tname_s, args_dict),
                        timeout=tool_timeout_s,
                    )
                content = out if isinstance(out, str) else json.dumps(out, ensure_ascii=False, default=str)
                call_cache[key] = content
                tool_outputs.append({"name": tname_s, "args": args_dict, "output": out})
                loop_messages.append(ToolMessage(tool_call_id=str(tc_id), content=content))
            except Exception as e:
                err = f"tool_execute_error: {e}"
                tool_outputs.append({"name": tname_s, "args": args_dict, "error": str(e)})
                loop_messages.append(ToolMessage(tool_call_id=str(tc_id), content=err))

    # 通用节点不做专用模板：优先直接返回 Skill 的展示结果（Markdown）
    answer = ""
    if tool_outputs:
        # 如果只调用了一个工具且返回为字符串，直接显示该输出
        if len(tool_outputs) == 1 and isinstance(tool_outputs[0].get("output"), str):
            answer = str(tool_outputs[0].get("output") or "").strip()
        else:
            # 若同时有其它结果，则隐藏“仅用于解析代码”的输出，避免用户看到一坨工具名+代码
            names = [str(it.get("name") or "") for it in tool_outputs]
            hide_resolver = "eastmoney_resolve_a_share_code" in names and len(tool_outputs) >= 2
            parts: list[str] = []
            for it in tool_outputs:
                name = it.get("name") or "tool"
                if hide_resolver and str(name) == "eastmoney_resolve_a_share_code":
                    continue
                out = it.get("output")
                err = it.get("error")
                if isinstance(out, str) and out.strip():
                    rendered = out.strip()
                    # 如果 Skill 已经返回 Markdown（例如以 ###/##/# 开头），不要再加工具名标题
                    if rendered.startswith("#"):
                        parts.append(rendered)
                    else:
                        parts.append(f"## {name}\n\n{rendered}")
                elif err:
                    parts.append(f"## {name}\n\n获取失败：{err}")
            answer = "\n\n---\n\n".join(parts).strip()
    if not answer:
        answer = last_free_text or "（本轮未调用工具，也未生成可展示内容）"

    raw_data = {"status": "success", "tool_outputs": tool_outputs}
    try:
        await _stream_text(str(rid or ""), answer)
    except Exception:
        pass
    return {
        "messages": [AIMessage(content=answer)],
        "raw_data": raw_data,
        "streamed_response": True,
        "next_node": "end",
    }


async def quant_analyst_node(state: AgentState):
    """【3. 量化分析师】修复模型不输出代码且产生幻觉的问题"""
    print("\n" + "=" * 50)
    print("--- [Worker] Quant Analyst 开始工作 ---")
    rid = state.get("request_id")

    # 注意：state["messages"] 里可能包含多轮历史，必须取“最近一次 human”作为当前用户指令
    user_query = ""
    for msg in reversed(state.get("messages", [])):
        if getattr(msg, "type", None) == "human":
            user_query = getattr(msg, "content", "") or ""
            break
    # 核心：确保获取到了 Data Scout 传来的数据
    raw_data = state.get('raw_data')
    if raw_data is None:
        print("!!! [Error] raw_data 为 None，无法进行量化分析 ---")
        return {
            "quant_results": {"error": "No market data available"},
            "messages": [AIMessage(content="量化分析失败：缺少市场数据")]
        }
    
    data_content = raw_data.get('data', '无可用数据')

    # ===================== 强一致性：直接在后端计算 MA10 =====================
    # 避免“让模型生成代码 + Docker 沙箱执行”带来的不确定性与耗时。
    # 优先使用 data_scout 附带的纯列表 ohlcv_records（raw_data['data'] 常为多段中文+JSON 拼接，无法整段 json.loads）。
    records = None
    ohlcv = raw_data.get("ohlcv_records") if isinstance(raw_data, dict) else None
    if isinstance(ohlcv, list) and len(ohlcv) > 0:
        records = ohlcv
    if records is None:
        try:
            if isinstance(data_content, str):
                import json as _json
                parsed = _json.loads(data_content)
            else:
                parsed = data_content

            if isinstance(parsed, list):
                records = parsed
            elif isinstance(parsed, dict) and isinstance(parsed.get("data"), list):
                records = parsed["data"]
            else:
                records = None
        except Exception:
            records = None

    if records is not None:
        # 统一 close 类型与字段名
        closes = []
        normalized = []
        for row in records:
            if not isinstance(row, dict):
                continue
            date = row.get("date") or row.get("Date") or ""
            close_val = row.get("close") if "close" in row else row.get("Close")
            try:
                close_f = float(close_val) if close_val is not None else None
            except Exception:
                close_f = None
            if not date or close_f is None:
                continue
            normalized.append({"date": date, "close": close_f})
            closes.append(close_f)

        if len(normalized) >= 1:
            result = []
            for i, item in enumerate(normalized):
                out = {"date": item["date"], "close": round(item["close"], 4)}
                if i >= 9:
                    window = closes[i-9:i+1]
                    out["moving_average_10"] = round(sum(window) / 10, 4)
                result.append(out)

            return {
                "messages": [AIMessage(content="量化计算完成。")],
                "quant_results": result
            }
        # 解析成功但数据为空（例如行情接口失败返回空列表）
        return {
            "messages": [AIMessage(content="量化计算未获得有效行情数据。")],
            "quant_results": []
        }

    # 禁止兜底生成“示例数据”——如果没有真实行情，必须显式失败并让上游重试/提示
    return {
        "messages": [AIMessage(content="量化分析已跳过：未获取到可解析的真实行情数据。")],
        "quant_results": {"error": "No valid market data"},
    }


async def risk_manager_node(state: AgentState):
    """【4. 风控官】R1 思维链审计"""
    print("--- [Worker] Risk Manager (R1) 正在进行深度审计 ---")
    rid = state.get("request_id")
    use_reasoner = bool(state.get("risk_use_reasoner", True))
    # 轻量风控：后端先把 raw_data/quant_results 摘要化，减少 token 与长文本生成，显著降延迟
    raw_data = state.get("raw_data") if isinstance(state, dict) else None
    raw_data = raw_data if isinstance(raw_data, dict) else {}
    quant_results = state.get("quant_results")

    code_6 = str(raw_data.get("resolved_a_share_code") or "").strip()
    ohlcv = raw_data.get("ohlcv_records") if isinstance(raw_data.get("ohlcv_records"), list) else []
    snap = raw_data.get("company_snapshot") if isinstance(raw_data.get("company_snapshot"), dict) else {}

    def _safe_float(v):
        try:
            if v is None:
                return None
            return float(v)
        except Exception:
            return None

    # OHLCV 摘要（最多取末 20 条）
    closes: list[float] = []
    vols: list[float] = []
    dates: list[str] = []
    for row in (ohlcv[-20:] if isinstance(ohlcv, list) else []):
        if not isinstance(row, dict):
            continue
        d = str(row.get("date") or row.get("Date") or "").strip()
        c = _safe_float(row.get("close") if "close" in row else row.get("Close"))
        v = _safe_float(row.get("volume") if "volume" in row else row.get("Volume"))
        if d and c is not None:
            dates.append(d)
            closes.append(c)
            if v is not None:
                vols.append(v)

    last_close = closes[-1] if closes else None
    first_close = closes[0] if len(closes) >= 2 else None
    change_pct = None
    if first_close and last_close is not None and first_close != 0:
        change_pct = (last_close / first_close - 1.0) * 100.0

    hi = max(closes) if closes else None
    lo = min(closes) if closes else None
    vol_peak = max(vols) if vols else None

    # 量化（MA10）摘要：quant_results 若为 list[{date, close, moving_average_10}]，取最后一个有效 ma10
    ma10_last = None
    if isinstance(quant_results, list) and quant_results:
        for it in reversed(quant_results):
            if not isinstance(it, dict):
                continue
            ma = it.get("moving_average_10") if "moving_average_10" in it else it.get("moving_average")
            ma = _safe_float(ma)
            if ma is not None:
                ma10_last = ma
                break

    # 快照关键字段（可能来自东财字段）
    pe = _safe_float(snap.get("f162_市盈率动") or snap.get("PE_TTM") or snap.get("pe"))
    pb = _safe_float(snap.get("f167_市净率") or snap.get("PB") or snap.get("pb"))
    mcap = _safe_float(snap.get("f116_总市值") or snap.get("market_cap") or snap.get("总市值"))

    context = {
        "ticker_code_6": code_6 or None,
        "window": {"start": dates[0] if dates else None, "end": dates[-1] if dates else None, "n": len(closes)},
        "price": {
            "last_close": last_close,
            "range_high": hi,
            "range_low": lo,
            "change_pct_window": change_pct,
            "ma10_last": ma10_last,
        },
        "volume": {"peak": vol_peak},
        "valuation": {"pe_ttm": pe, "pb": pb, "market_cap": mcap},
        "warnings": raw_data.get("warnings") or raw_data.get("errors") or None,
    }
    risk_base = agent_store.system_prompt_for("risk_manager")
    if use_reasoner:
        async with aperf_block(
            "llm.risk_manager.ainvoke",
            rid=rid,
            meta={"model": _cfg.get("model_reasoner")},
        ):
            response = await reasoning_llm.ainvoke(
                [
                    SystemMessage(content=risk_base),
                    HumanMessage(content=f"请进行风险评估（结构化输出，避免编造数据）：\n{context}"),
                ]
            )
    else:
        fast_risk_llm = ChatOpenAI(
            model=_cfg["model_chat"],
            openai_api_key=_cfg["api_key"],
            openai_api_base=_cfg["base_url"],
            timeout=60,
            temperature=0,
            max_tokens=520,
        )
        async with aperf_block(
            "llm.risk_manager.fast_chat.ainvoke",
            rid=rid,
            meta={"model": _cfg.get("model_chat")},
        ):
            response = await fast_risk_llm.ainvoke(
                [
                    SystemMessage(content=risk_base),
                    HumanMessage(
                        content=(
                            "请基于以下结构化摘要做【轻量风险评估】。\n"
                            "要求：\n"
                            "1) 只输出 8-12 条要点，使用中文编号 1-12；每条 1-2 句；总字数尽量 < 500。\n"
                            "2) 不要编造任何未提供的财务/经营数据；如缺失请写“数据缺失”。\n"
                            "3) 覆盖：估值/价格位置/趋势与均线/流动性与波动/事件与数据源风险/可验证观察点。\n"
                            f"\n摘要(JSON)：{json.dumps(context, ensure_ascii=False, default=str)}"
                        )
                    ),
                ]
            )

    if use_reasoner:
        # 调试：打印完整的 response 对象
        print(f"--- [DEBUG Risk Manager] Response 类型: {type(response)} ---")
        print(f"--- [DEBUG Risk Manager] Response content 长度: {len(response.content) if response.content else 0} 字 ---")
        print(f"--- [DEBUG Risk Manager] Response 内容前200字: {response.content[:200] if response.content else 'None'}... ---")
        print(f"--- [DEBUG Risk Manager] Additional kwargs keys: {list(response.additional_kwargs.keys())} ---")

        thought = ""
        # 方法1：从 additional_kwargs 提取 reasoning_content（DeepSeek R1 专用字段）
        if hasattr(response, "additional_kwargs") and "reasoning_content" in response.additional_kwargs:
            thought = response.additional_kwargs["reasoning_content"]
            print(
                f"--- [DEBUG] ✅ 从 additional_kwargs['reasoning_content'] 提取到思考过程，长度: {len(thought)} 字 ---"
            )
        # 方法2：从 content 中提取 <think> 标签
        elif response.content and "<think>" in response.content:
            thought_match = re.search(r"<think>(.*?)</think>", response.content, re.DOTALL)
            if thought_match:
                thought = thought_match.group(1).strip()
                print(f"--- [DEBUG] ✅ 从 <think> 标签提取到思考过程，长度: {len(thought)} 字 ---")

        # 如果还是没有思考内容，生成一个默认的（避免前端 thought 区域为空时困惑）
        if not thought:
            thought = "（未提取到可展示的推理过程）"
        print(f"--- [Risk Manager] 最终思考过程长度: {len(thought)} 字 ---")
        print(f"--- [Risk Manager] 思考过程前100字: {thought[:100]}... ---")
        print(f"--- [Risk Manager] 思考过程后100字: ...{thought[-100:]} ---")
    else:
        # 快速路径：不输出 reasoning_chain，避免把正文当成“R1 推理过程”
        thought = ""

    return {
        "messages": [response],
        "reasoning_chain": thought,
        "risk_audit_completed": True,
    }


async def editor_node(state: AgentState):
    """【5. 主编】撰写报告（强力调试版）"""
    print("--- [Worker] Editor 正在撰写最终研报 ---")
    rid = state.get("request_id")

    # 1. 准备数据
    raw_data = state.get('raw_data') or "（无市场数据）"
    quant_res = state.get('quant_results')
    quant_str = str(quant_res) if quant_res else "（无量化数据）"
    reasoning = state.get('reasoning_chain') or "（无风险审计）"

    # 获取用户指令：必须使用“最近一次 human”，避免取到旧问题导致报告错位
    user_instruction = "分析目标股票"
    for msg in reversed(state.get('messages', [])):
        if getattr(msg, "type", None) == 'human':
            user_instruction = getattr(msg, "content", None) or user_instruction
            break

    # 2. 构造 Prompt
    system_prompt = agent_store.system_prompt_for("editor") + (
        "\n\n【重要】请直接输出研报正文，不要使用任何工具，不要输出XML标签。\n"
        "请严格依据「数据/量化/审计」中的数字与文本撰写，不要编造未提供的数据。"
    )

    human_prompt = (
        f"指令：{user_instruction}\n"
        f"数据：{raw_data}\n"
        f"量化：{quant_str}\n"
        f"审计：{reasoning}\n\n"
        "请立刻撰写报告（不少于300字）："
    )

    try:
        # 3. 调用模型 - 使用纯净版 LLM，启用流式输出
        pure_editor_llm = ChatOpenAI(
            model=_cfg["model_chat"],
            openai_api_key=_cfg["api_key"],
            openai_api_base=_cfg["base_url"],
            timeout=60,
            streaming=True  # 启用流式输出
        )
        
        # 使用流式调用并收集完整响应
        full_content = ""
        async with aperf_block(
            "llm.editor.astream.total",
            rid=rid,
            meta={"model": _cfg.get("model_chat")},
        ):
            async for chunk in pure_editor_llm.astream([
                SystemMessage(content=system_prompt),
                HumanMessage(content=human_prompt)
            ]):
                if chunk.content:
                    # 研报正文流式推送（给 SSE 层消费）
                    try:
                        await stream_publish(str(rid or ""), str(chunk.content))
                    except Exception:
                        pass
                    full_content += chunk.content
        
        report = AIMessage(content=full_content)

        # ================== 🕵️‍♂️ 侦探模式：打印 AI 到底回了什么 ==================
        print(f"\n--- [DEBUG EDITOR RAW] 类型: {type(report)} ---")
        print(f"--- [DEBUG EDITOR RAW] Content: {repr(report.content)} ---")
        # =====================================================================

        # 4. 提取内容（容错处理）
        final_text = report.content

        # 情况 B: AI 真的交白卷
        if not final_text:
            final_text = (
                f"【自动生成的兜底报告】\n\n"
                f"由于模型服务返回空内容，系统根据现有数据自动汇总：\n"
                f"1. 目标：{user_instruction}\n"
                f"2. 量化分析：检测到10日均线数据 {quant_str}。\n"
                f"3. 风险提示：{reasoning}\n\n"
                f"请检查后端日志中的 [DEBUG EDITOR RAW] 以排查模型问题。"
            )

    except Exception as e:
        print(f"!!! Editor 节点报错: {e}")
        final_text = f"（研报生成过程中发生系统错误：{e}）"

    # 5. 返回结果
    return {
        "messages": [AIMessage(content=final_text)],
        "quant_results": state.get('quant_results'),
        "full_report": final_text,  # <--- 只要这里有字，前端就有字！
        "next_node": "end"
    }


def _detect_export_need(text: str) -> dict:
    """
    在用户指令中检测“导出/打印/生成 Word/PDF/研报文档”等需求，并推断参数。
    """
    t = (text or "").strip()
    t_l = t.lower()
    hit = bool(
        re.search(r"导出|导成|输出文件|生成文件|打印报告|打印研报|下载报告|下载研报|生成\s*word|word\s*文档|生成\s*docx|docx|生成\s*pdf|pdf", t, re.I)
        or ("研报" in t and re.search(r"word|docx|pdf|文档|文件|下载|打印|导出", t, re.I))
    )
    file_format = "docx"
    if re.search(r"\bpdf\b|生成\s*pdf|导出\s*pdf", t_l, re.I):
        file_format = "pdf"
    template_style = "formal" if re.search(r"正式|研报|投研|form(al)?", t, re.I) else "simple"
    # 猜公司名：优先取连续中文片段
    company = ""
    m = re.search(r"([\u4e00-\u9fff]{2,20})", t)
    if m:
        company = m.group(1)
    return {
        "export_requested": hit,
        "export_file_format": file_format,
        "export_template_style": template_style,
        "export_company_name": company,
    }


async def doc_architect_node(state: AgentState):
    """
    【6. 文档架构师】将 editor_node 产出的 Markdown/正文导出为 docx/pdf，并把下载链接加入最终回复。
    """
    rid = state.get("request_id")
    # 1) 允许上游显式写入 export_requested，否则从“最近一次 human 指令”中猜
    export_requested = bool(state.get("export_requested", False))
    file_format = str(state.get("export_file_format") or "docx")
    template_style = str(state.get("export_template_style") or "formal")
    company_name = str(state.get("export_company_name") or "").strip()

    if not export_requested:
        user_text = ""
        for msg in reversed(state.get("messages", [])):
            if getattr(msg, "type", None) == "human":
                user_text = getattr(msg, "content", "") or ""
                break
        det = _detect_export_need(user_text)
        export_requested = bool(det["export_requested"])
        file_format = str(det["export_file_format"] or file_format)
        template_style = str(det["export_template_style"] or template_style)
        company_name = company_name or str(det.get("export_company_name") or "")

    if not export_requested:
        return {"next_node": "end"}

    markdown = (state.get("full_report") or "").strip()
    if not markdown:
        # 兜底：从最后一条消息里拿文本
        msgs = state.get("messages") or []
        if msgs:
            markdown = str(getattr(msgs[-1], "content", "") or "").strip()

    if not markdown:
        return {
            "messages": [AIMessage(content="导出失败：未找到可导出的报告内容。")],
            "next_node": "end",
        }

    try:
        async with aperf_block(
            "tool.doc_architect",
            rid=rid,
            meta={"format": file_format, "style": template_style, "chars": len(markdown)},
        ):
            url = await tool_registry.execute_tool_by_name(
                "doc_architect",
                {
                    "markdown": markdown,
                    "company_name": company_name,
                    "file_format": file_format,
                    "template_style": template_style,
                },
            )
    except Exception as e:
        return {
            "messages": [AIMessage(content=f"导出失败：{e}")],
            "next_node": "end",
        }

    url_s = str(url or "").strip()
    if not url_s:
        url_s = "（未返回有效下载链接）"

    extra = f"\n\n文档已导出，下载链接：{url_s}"
    merged = ((state.get("full_report") or "").strip() + extra).strip()
    return {
        "messages": [AIMessage(content=f"已为你导出文档。\n\n下载链接：{url_s}")],
        "full_report": merged,
        "export_file_url": url_s,
        "next_node": "end",
    }


async def news_summarizer_node(state: AgentState):
    """【新闻摘要节点】专门处理新闻类问题，不进行量化分析"""
    print("--- [Worker] News Summarizer 正在生成新闻摘要 ---")
    rid = state.get("request_id")
    
    # 获取最新的用户消息
    messages = state["messages"]
    user_query = messages[-1].content if messages else ""
    
    news_data = state.get('raw_data', {}).get('data', '无新闻数据')
    
    system_prompt = agent_store.system_prompt_for("news_summarizer")
    
    human_prompt = f"""
    用户问题：{user_query}
    
    新闻数据：{news_data}
    
    请根据以上新闻数据，生成详细的新闻分析报告。
    """
    
    try:
        pure_llm = ChatOpenAI(
            model=_cfg["model_chat"],
            openai_api_key=_cfg["api_key"],
            openai_api_base=_cfg["base_url"],
            timeout=60,
            streaming=True
        )
        
        full_content = ""
        async with aperf_block(
            "llm.news_summarizer.astream.total",
            rid=rid,
            meta={"model": _cfg.get("model_chat")},
        ):
            async for chunk in pure_llm.astream([
                SystemMessage(content=system_prompt),
                HumanMessage(content=human_prompt)
            ]):
                if chunk.content:
                    try:
                        await stream_publish(str(rid or ""), str(chunk.content))
                    except Exception:
                        pass
                    full_content += chunk.content
        
        print(f"--- [News Summarizer] 摘要生成完成，长度: {len(full_content)} 字 ---")
        
        return {
            "messages": [AIMessage(content=full_content)],
            "full_report": full_content,
            "streamed_response": True,
            "next_node": "end"
        }
        
    except Exception as e:
        print(f"!!! News Summarizer 节点报错: {e}")
        fallback_text = f"根据获取的新闻数据，{user_query}\n\n数据：{news_data}"
        
        return {
            "messages": [AIMessage(content=fallback_text)],
            "full_report": fallback_text,
            "next_node": "end"
        }