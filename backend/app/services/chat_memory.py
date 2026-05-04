"""
对话记忆服务：短期上下文窗口裁剪、长期摘要块落库/向量检索，供 chat API 与 Agent 拼装消息。
"""
from __future__ import annotations

import asyncio
import logging
from typing import List, Optional, Sequence, Tuple

import tiktoken
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from sqlalchemy import select, text, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import settings
from app.core.database import AsyncSessionLocal
from app.models.chat import ChatMessage, ChatSession, SessionMemoryChunk

logger = logging.getLogger(__name__)

_enc = tiktoken.get_encoding("cl100k_base")

def _embeddings_cfg() -> tuple[str, str, str]:
    """
    返回 (model, api_key, base_url)。
    - DeepSeek: text-embedding-3-small（默认）
    - MiniMax: embo-01（用户可在 .env 覆盖）
    """
    provider = (getattr(settings, "EMBEDDINGS_PROVIDER", "deepseek") or "deepseek").strip().lower()
    if provider == "minimax":
        model = (getattr(settings, "MINIMAX_EMBEDDING_MODEL", None) or "embo-01").strip()
        api_key = (getattr(settings, "MINIMAX_API_KEY", None) or "").strip()
        base_url = (getattr(settings, "MINIMAX_BASE_URL", None) or "").strip().rstrip("/")
        if not api_key:
            raise RuntimeError("EMBEDDINGS_PROVIDER=minimax 但未配置 MINIMAX_API_KEY")
        return model, api_key, base_url
    model = (getattr(settings, "DEEPSEEK_EMBEDDING_MODEL", None) or "text-embedding-3-small").strip()
    api_key = (getattr(settings, "DEEPSEEK_API_KEY", None) or "").strip()
    base_url = (getattr(settings, "DEEPSEEK_BASE_URL", None) or "").strip().rstrip("/")
    if not api_key:
        raise RuntimeError("EMBEDDINGS_PROVIDER=deepseek 但未配置 DEEPSEEK_API_KEY")
    return model, api_key, base_url


def count_tokens(text: str) -> int:
    if not text:
        return 0
    return len(_enc.encode(text))


def _message_line_tokens(role: str, content: str) -> int:
    label = "User: " if role == "user" else "Assistant: "
    return count_tokens(label + (content or ""))


def select_messages_within_token_budget(
    records_chronological: Sequence[ChatMessage],
    max_tokens: int,
) -> List[ChatMessage]:
    """从最新往旧取消息，总 token 不超过 max_tokens，返回仍按时间正序。"""
    if max_tokens <= 0 or not records_chronological:
        return []
    picked: List[ChatMessage] = []
    used = 0
    for rec in reversed(records_chronological):
        t = _message_line_tokens(rec.role, rec.content or "")
        if not picked:
            if t > max_tokens:
                return [rec]
            picked.append(rec)
            used = t
            continue
        if used + t > max_tokens:
            break
        picked.append(rec)
        used += t
    picked.reverse()
    return picked


def records_to_langchain(selected: Sequence[ChatMessage]) -> List[BaseMessage]:
    out: List[BaseMessage] = []
    for rec in selected:
        if rec.role == "user":
            out.append(HumanMessage(content=rec.content or ""))
        elif rec.role == "assistant":
            out.append(AIMessage(content=rec.content or ""))
    return out


def build_history_system_message(ltm_snippets: Sequence[str]) -> Optional[SystemMessage]:
    if not ltm_snippets:
        return None
    body = "\n---\n".join(s.strip() for s in ltm_snippets if s and s.strip())
    if not body:
        return None
    inject_budget = getattr(settings, "CHAT_LTM_INJECT_MAX_TOKENS", 1200)
    if count_tokens(body) > inject_budget:
        # 从前往后截断到预算（保留靠前的摘要通常更旧，此处改为从后往前保留更相关？简单按字符截断 token）
        while body and count_tokens(body) > inject_budget:
            body = body[: int(len(body) * 0.85)]
        body = body.rstrip() + "\n…（历史摘要已截断）"
    content = (
        "以下为从本会话早期轮次中检索到的相关历史摘要，供理解指代与背景；"
        "其中事实以当前检索与数据为准。\n"
        f"<History>\n{body}\n</History>"
    )
    return SystemMessage(content=content)


async def search_ltm_snippets(
    db: AsyncSession,
    session_id: str,
    query: str,
    top_k: int,
) -> List[str]:
    if top_k <= 0 or not query.strip():
        return []
    model, api_key, base_url = _embeddings_cfg()
    embedder = OpenAIEmbeddings(
        model=model,
        openai_api_key=api_key,
        openai_api_base=base_url,
    )
    try:
        vec = await embedder.aembed_query(query)
    except Exception as e:
        logger.warning("LTM query embedding failed: %s", e)
        return []

    emb_lit = "[" + ",".join(map(str, vec)) + "]"
    sql = text(
        """
        SELECT summary_text
        FROM session_memory_chunks
        WHERE session_id = :sid AND embedding IS NOT NULL
        ORDER BY embedding <=> CAST(:qv AS vector)
        LIMIT :k
        """
    )
    try:
        res = await db.execute(sql, {"sid": session_id, "qv": emb_lit, "k": top_k})
        rows = res.fetchall()
        return [r[0] for r in rows if r and r[0]]
    except Exception as e:
        logger.warning("LTM vector search failed: %s", e)
        return []


_SUMMARY_LLM: Optional[ChatOpenAI] = None


def _summary_llm() -> ChatOpenAI:
    global _SUMMARY_LLM
    if _SUMMARY_LLM is None:
        provider = (getattr(settings, "LLM_PROVIDER", "deepseek") or "deepseek").strip().lower()
        if provider == "minimax":
            api_key = getattr(settings, "MINIMAX_API_KEY", None)
            base_url = getattr(settings, "MINIMAX_BASE_URL", None)
            model = getattr(settings, "MINIMAX_MODEL_CHAT", "MiniMax-M2.7")
        else:
            api_key = getattr(settings, "DEEPSEEK_API_KEY", None)
            base_url = getattr(settings, "DEEPSEEK_BASE_URL", None)
            model = getattr(settings, "DEEPSEEK_MODEL_CHAT", "deepseek-chat")
        _SUMMARY_LLM = ChatOpenAI(
            model=str(model),
            openai_api_key=str(api_key or ""),
            openai_api_base=str(base_url or ""),
            timeout=90,
        )
    return _SUMMARY_LLM


async def fold_evicted_messages_to_ltm(
    session_id: str,
    first_in_window_message_id: int,
    ltm_watermark_message_id: int,
) -> None:
    """
    将 (watermark, first_in_window) 区间内的消息摘要后写入 session_memory_chunks，并推进水位。
    在独立 DB 会话中运行，供 asyncio.create_task / BackgroundTasks 调用。
    """
    min_chars = getattr(settings, "CHAT_LTM_MIN_CHARS_TO_FOLD", 120)
    model, api_key, base_url = _embeddings_cfg()
    async with AsyncSessionLocal() as db:
        try:
            sess_row = await db.execute(
                select(ChatSession).where(ChatSession.session_id == session_id)
            )
            session = sess_row.scalar_one_or_none()
            if not session:
                return

            wm = session.ltm_watermark_message_id or 0
            # 以库内最新水位为准，避免并发重复
            if wm > ltm_watermark_message_id:
                ltm_watermark_message_id = wm

            q = await db.execute(
                select(ChatMessage)
                .where(ChatMessage.session_id == session_id)
                .where(ChatMessage.id > ltm_watermark_message_id)
                .where(ChatMessage.id < first_in_window_message_id)
                .order_by(ChatMessage.id.asc())
            )
            evicted = list(q.scalars().all())
            if not evicted:
                return

            transcript = "\n\n".join(
                f"{'User' if m.role == 'user' else 'Assistant'}: {m.content or ''}"
                for m in evicted
            )
            if len(transcript.strip()) < min_chars:
                await db.execute(
                    update(ChatSession)
                    .where(ChatSession.session_id == session_id)
                    .values(ltm_watermark_message_id=first_in_window_message_id - 1)
                )
                await db.commit()
                return

            prompt = (
                "请将以下对话片段压缩为一条中文摘要，保留：涉及的公司/股票/数字、用户核心问题、"
                "助手的关键结论。忽略寒暄。不超过 400 字，条列或短段落均可。\n\n"
                f"{transcript[:50000]}"
            )
            llm = _summary_llm()
            resp = await llm.ainvoke([HumanMessage(content=prompt)])
            summary = (resp.content or "").strip()
            if not summary:
                return

            embedder = OpenAIEmbeddings(model=model, openai_api_key=api_key, openai_api_base=base_url)
            try:
                emb_list = await embedder.aembed_query(summary)
            except Exception as e:
                logger.warning("LTM summary embedding failed, store without embedding: %s", e)
                emb_list = None

            chunk = SessionMemoryChunk(
                session_id=session_id,
                summary_text=summary,
                embedding=emb_list,
                source_min_message_id=evicted[0].id,
                source_max_message_id=evicted[-1].id,
            )
            db.add(chunk)
            new_wm = first_in_window_message_id - 1
            await db.execute(
                update(ChatSession)
                .where(ChatSession.session_id == session_id)
                .values(ltm_watermark_message_id=new_wm)
            )
            await db.commit()
            logger.info(
                "LTM fold ok session=%s messages %s-%s -> chunk, watermark=%s",
                session_id,
                evicted[0].id,
                evicted[-1].id,
                new_wm,
            )
        except Exception as e:
            logger.exception("LTM fold failed session=%s: %s", session_id, e)
            await db.rollback()


def schedule_ltm_fold(
    session_id: Optional[str],
    first_in_window_message_id: Optional[int],
    ltm_watermark_message_id: int,
) -> None:
    if not session_id or first_in_window_message_id is None:
        return
    if first_in_window_message_id <= 1:
        return
    asyncio.create_task(
        fold_evicted_messages_to_ltm(
            session_id,
            first_in_window_message_id,
            ltm_watermark_message_id,
        )
    )


async def build_chat_context_messages(
    db: AsyncSession,
    session_id: str,
    user_message_text: str,
) -> Tuple[List[BaseMessage], Optional[int], int]:
    """
    返回 (messages_for_graph, first_message_id_in_window, ltm_watermark_before_fold).

    messages_for_graph：可选 leading SystemMessage(<History>) + 工作窗口内的 Human/AI 消息（已含本轮用户，来自 DB 最新一条）。
    """
    fetch_limit = getattr(settings, "CHAT_HISTORY_FETCH_LIMIT", 200)
    wm_row = await db.execute(
        select(ChatSession).where(ChatSession.session_id == session_id)
    )
    session = wm_row.scalar_one_or_none()
    ltm_wm = int(session.ltm_watermark_message_id or 0) if session else 0

    r = await db.execute(
        select(ChatMessage)
        .where(ChatMessage.session_id == session_id)
        .order_by(ChatMessage.id.desc())
        .limit(fetch_limit)
    )
    records = list(reversed(list(r.scalars().all())))
    if not records:
        return [HumanMessage(content=user_message_text)], None, ltm_wm

    top_k = getattr(settings, "CHAT_LTM_TOP_K", 3)
    ltm_snippets = await search_ltm_snippets(db, session_id, user_message_text, top_k)
    sys_hist = build_history_system_message(ltm_snippets)
    sys_tokens = count_tokens(sys_hist.content) if sys_hist else 0

    budget = getattr(settings, "CHAT_WORKING_MEMORY_MAX_TOKENS", 4000)
    working_budget = max(256, budget - sys_tokens - 32)

    selected = select_messages_within_token_budget(records, working_budget)
    if not selected:
        return [HumanMessage(content=user_message_text)], None, ltm_wm
    lc = records_to_langchain(selected)

    first_id = selected[0].id

    out: List[BaseMessage] = []
    if sys_hist:
        out.append(sys_hist)
    out.extend(lc)

    return out, first_id, ltm_wm
