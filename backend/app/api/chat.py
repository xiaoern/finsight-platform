"""聊天 HTTP API：流式/非流式对话、调用 LangGraph、拼装会话上下文与长期记忆调度。"""
from datetime import datetime, timezone
from typing import Optional, Tuple

import os
from fastapi import APIRouter, Depends
from fastapi.responses import StreamingResponse
from langchain_core.messages import HumanMessage
from app.core.database import get_db
from app.core.perf import aperf_block, perf_enabled
from app.core.stream_bus import get_queue as get_stream_queue, remove_queue as remove_stream_queue
from app.services.chat_memory import build_chat_context_messages, schedule_ltm_fold
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select
from app.models.chat import ChatSession, ChatMessage
import json
import traceback
import uuid
import asyncio

router = APIRouter()


def _chain_end_output_as_dict(event: dict) -> dict:
    """
    LangGraph astream_events(version='v2') 下，部分 on_chain_end 的 data['output']
    可能是 str 或其它类型；仅在为 dict 时按节点输出解析，避免 AttributeError。
    """
    raw = event.get("data", {}).get("output")
    return raw if isinstance(raw, dict) else {}


@router.get("/chat")
async def chat_endpoint(
    message: str,
    session_id: str = None,
    knowledge_base_name: str = "default",
    use_knowledge_retrieval: bool = True,
    risk_use_reasoner: bool = True,
    db: AsyncSession = Depends(get_db),
):
    async def event_generator():
        rid = uuid.uuid4().hex[:8]
        print(
            f"\n>>> [API Stream] 收到请求: {message[:30]}... "
            f"(Session: {session_id}, knowledge_base_name={knowledge_base_name!r}, "
            f"use_knowledge_retrieval={use_knowledge_retrieval})"
        )
        # 诊断：确保你能看到 PERF 是否真的开启（避免“以为重启/设 env 了但进程没拿到”）
        _env_perf = os.getenv("FINSIGHT_PERF")
        _perf_on = perf_enabled()
        print(f"[PERF] rid={rid} enabled={_perf_on} FINSIGHT_PERF={_env_perf!r}")
        if _perf_on:
            print(f"[PERF] rid={rid} request_start")

        # 首轮推给前端：当前请求携带的知识库名 + 知识库节点内实际检索范围（与 KB_CHAT_SEARCH_ALL_IF_DEFAULT 一致）
        from app.core.config import settings

        def _retrieval_scope_hint(requested: str) -> tuple[str, str]:
            req = (requested or "").strip() or "default"
            if getattr(settings, "KB_CHAT_SEARCH_ALL_IF_DEFAULT", True):
                if req.lower() == "default":
                    return req, "全部知识库（已开启 default→全库检索）"
                return req, f"仅「{req}」"
            return req, f"仅「{req}」"

        meta_payload: dict = {
            "type": "meta",
            "use_knowledge_retrieval": bool(use_knowledge_retrieval),
        }
        if use_knowledge_retrieval:
            _req_disp, _scope = _retrieval_scope_hint(knowledge_base_name)
            meta_payload["knowledge_base_requested"] = _req_disp
            meta_payload["retrieval_scope_hint"] = _scope
        else:
            meta_payload["knowledge_base_requested"] = (
                (knowledge_base_name or "").strip() or "default"
            )
            meta_payload["retrieval_scope_hint"] = (
                "知识库检索已关闭；由意图进入「新闻摘要」或「完整研报」或闲聊"
            )
        yield "data: " + json.dumps(meta_payload, ensure_ascii=False) + "\n\n"

        if not session_id:
            print(
                "[WARNING] No session_id provided; 消息与会话级记忆（chat_memory）将无法持久化"
            )
        else:
            print(f"[INFO] session_id={session_id}")

        # 保存用户消息到数据库
        if session_id:
            try:
                # 检查会话是否存在
                async with aperf_block("db.load_session", rid=rid, meta={"session_id": session_id}):
                    session_result = await db.execute(
                        select(ChatSession).where(ChatSession.session_id == session_id)
                    )
                session = session_result.scalar_one_or_none()
                
                if session:
                    # 保存用户消息
                    user_message = ChatMessage(
                        session_id=session_id,
                        role="user",
                        content=message
                    )
                    db.add(user_message)
                    
                    # 如果是第一条消息，更新会话标题
                    if session.title == "新对话":
                        # 取前30个字符作为标题，更容易识别
                        session.title = message[:30] + ("..." if len(message) > 30 else "")
                    
                    session.updated_at = datetime.now(timezone.utc)
                    async with aperf_block("db.commit_user_message", rid=rid):
                        await db.commit()
                    print(f"[SUCCESS] User message saved to session {session_id}")
                    print(f"[INFO] Session title: {session.title}")
            except Exception as e:
                print(f"[WARNING] Failed to save user message: {e}")
        
        # 用于累积 AI 回复内容
        ai_response_content = ""
        ai_thought_content = ""
        ai_quant_data = None
        # editor 节点的流式正文队列（由 nodes.editor_node 推送）
        editor_stream_q = get_stream_queue(rid)
        
        # 用于追踪已处理的事件，避免重复
        processed_events = set()
        ltm_fold_ctx: Optional[Tuple[str, Optional[int], int]] = None

        try:
            # 动态导入 app_graph（确保在初始化后获取）
            from app.agents.graph import app_graph

            if app_graph is None:
                raise RuntimeError(
                    "app_graph is not initialized. Ensure init_graph() ran at startup."
                )

            # 工作记忆（token 滑动窗口）+ 长期记忆摘要检索注入 <History>；已含本轮用户消息（落库后从 DB 选取）
            context_messages = [HumanMessage(content=message)]
            if session_id:
                try:
                    async with aperf_block(
                        "memory.build_chat_context_messages",
                        rid=rid,
                        meta={"session_id": session_id},
                    ):
                        context_messages, first_wid, ltm_wm = await build_chat_context_messages(
                            db, session_id, message
                        )
                    ltm_fold_ctx = (session_id, first_wid, ltm_wm)
                    print(
                        f"[INFO] 对话上下文: {len(context_messages)} 条消息 "
                        f"(窗口首条 message_id={first_wid}, ltm_watermark={ltm_wm})"
                    )
                except Exception as e:
                    print(f"[WARNING] 构建对话记忆上下文失败，退回单条用户消息: {e}")
                    ltm_fold_ctx = None

            initial_input = {
                "messages": context_messages,
                "knowledge_base_name": knowledge_base_name,
                "use_knowledge_retrieval": bool(use_knowledge_retrieval),
                "request_id": rid,
                "risk_use_reasoner": bool(risk_use_reasoner),
            }

            async with aperf_block("graph.astream_events.total", rid=rid):
                # 同时等待 graph event 与 editor chunk，保证 editor 真正流式输出
                event_iter = app_graph.astream_events(initial_input, version="v2").__aiter__()
                next_event_task = asyncio.create_task(event_iter.__anext__())
                next_chunk_task = asyncio.create_task(editor_stream_q.get())

                async def _safe_cancel(t: asyncio.Task):
                    try:
                        t.cancel()
                    except Exception:
                        return

                while True:
                    done, pending = await asyncio.wait(
                        {next_event_task, next_chunk_task},
                        return_when=asyncio.FIRST_COMPLETED,
                    )

                    # 先处理 editor chunk（优先让用户看到字）
                    if next_chunk_task in done:
                        try:
                            txt = next_chunk_task.result()
                        except Exception:
                            txt = ""
                        if txt:
                            yield f"data: {json.dumps({'type': 'token', 'content': txt})}\n\n"
                        # 继续等待下一段 chunk
                        next_chunk_task = asyncio.create_task(editor_stream_q.get())

                    # 再处理 graph event（若本轮没有 event 完成，则回到 wait 继续等）
                    if next_event_task not in done:
                        continue
                    try:
                        event = next_event_task.result()
                    except StopAsyncIteration:
                        break
                    # 预取下一条 event，保证持续推进
                    next_event_task = asyncio.create_task(event_iter.__anext__())
                    kind = event["event"]
                
                    # 调试：打印所有事件类型
                    if kind not in ["on_chain_start", "on_chain_end"]:
                        print(f"[Event] {kind}")

                    def _extract_stream_text(ev: dict) -> str:
                        data = ev.get("data") or {}
                        chunk = data.get("chunk") or data.get("delta") or data.get("output")
                        if chunk is None:
                            return ""
                        # 常见：字符串
                        if isinstance(chunk, str):
                            return chunk
                        # 常见：对象/消息块（有 content 属性）
                        c_attr = getattr(chunk, "content", None)
                        if isinstance(c_attr, str) and c_attr:
                            return c_attr
                        # 常见：dict，直接有 content / message.content
                        if isinstance(chunk, dict):
                            c = chunk.get("content")
                            if isinstance(c, str) and c:
                                return c
                            msg = chunk.get("message")
                            if isinstance(msg, dict):
                                mc = msg.get("content")
                                if isinstance(mc, str) and mc:
                                    return mc
                            # generations: [{text: "..."}]
                            gens = chunk.get("generations")
                            if isinstance(gens, list) and gens:
                                g0 = gens[0]
                                if isinstance(g0, dict):
                                    t = g0.get("text")
                                    if isinstance(t, str) and t:
                                        return t
                        return ""

                    # 1. 捕获节点切换
                    if kind == "on_chain_start":
                        node_name = event.get("metadata", {}).get(
                            "langgraph_node", event.get("name")
                        )
                        if node_name in [
                            "intent_classifier",
                            "chat_agent",
                            "knowledge_agent",
                            "supervisor",
                            "data_scout",
                            "tool_assistant",
                            "quant_analyst",
                            "risk_manager",
                            "editor",
                            "news_summarizer",
                        ]:
                            print(f"--- [Node Start] 正在进入节点: {node_name} ---")
                            yield f"data: {json.dumps({'type': 'node', 'content': node_name})}\n\n"

                    # 2. 捕获节点结束
                    if kind == "on_chain_end":
                        node_name = event.get("metadata", {}).get("langgraph_node")

                        # 捕获普通对话结束
                        if node_name == "chat_agent":
                            output = _chain_end_output_as_dict(event)
                            messages = output.get("messages", [])
                            if messages:
                                last_msg = messages[-1]
                                content = ""
                                if isinstance(last_msg, dict):
                                    content = last_msg.get('content', '')
                                elif hasattr(last_msg, 'content'):
                                    content = last_msg.content
                                else:
                                    content = str(last_msg)

                                # chat_agent 也可能触发多次链路结束事件，做去重避免同一轮回复重复推送
                                dedup_key = f"chat_agent:{hash(content)}"
                                if dedup_key in processed_events:
                                    print(f"--- [Chat Agent End] 内容已处理，跳过重复发送 ---")
                                    continue
                                processed_events.add(dedup_key)
                                
                                print(f"--- [Chat Agent End] 开始发送回复，长度: {len(content)} 字 ---")
                                # 若节点已在后端按 chunk 流式推送，则这里避免重复发送
                                if not bool(output.get("streamed_response")):
                                    if content:
                                        yield f"data: {json.dumps({'type': 'token', 'content': content})}\n\n"
                                print(f"--- [Chat Agent End] 发送完成 ---")
                                # chat_agent 的最终输出由本分支逐字推送，因此这里也要用于落库
                                ai_response_content = content
                    
                        # 捕获知识库问答结束（新增）
                        if node_name == "knowledge_agent":
                            output = _chain_end_output_as_dict(event)
                            messages = output.get("messages", [])
                            if messages:
                                last_msg = messages[-1]
                                content = ""
                                if isinstance(last_msg, dict):
                                    content = last_msg.get('content', '')
                                elif hasattr(last_msg, 'content'):
                                    content = last_msg.content
                                else:
                                    content = str(last_msg)
                                
                                # 使用节点名称 + 内容哈希作为去重键
                                dedup_key = f"knowledge_agent:{hash(content)}"
                                
                                # 检查是否已处理过此内容
                                if dedup_key in processed_events:
                                    print(f"--- [Knowledge Agent End] 内容已处理，跳过重复发送 ---")
                                    continue
                                
                                # 标记为已处理
                                processed_events.add(dedup_key)
                                
                                print(f"--- [Knowledge Agent End] 开始发送回复，长度: {len(content)} 字 ---")
                                if not bool(output.get("streamed_response")):
                                    if content:
                                        yield f"data: {json.dumps({'type': 'token', 'content': content})}\n\n"
                                print(f"--- [Knowledge Agent End] 发送完成 ---")
                                
                                # 保存 AI 回复
                                ai_response_content = content

                        # 捕获通用工具助手结束（新增）
                        if node_name == "tool_assistant":
                            output = _chain_end_output_as_dict(event)
                            messages = output.get("messages", [])
                            if messages:
                                last_msg = messages[-1]
                                content = ""
                                if isinstance(last_msg, dict):
                                    content = last_msg.get("content", "")
                                elif hasattr(last_msg, "content"):
                                    content = last_msg.content
                                else:
                                    content = str(last_msg)

                                dedup_key = f"tool_assistant:{hash(content)}"
                                if dedup_key in processed_events:
                                    print(
                                        "--- [Tool Assistant End] 内容已处理，跳过重复发送 ---"
                                    )
                                    continue
                                processed_events.add(dedup_key)

                                print(
                                    f"--- [Tool Assistant End] 开始发送回复，长度: {len(content)} 字 ---"
                                )
                                if not bool(output.get("streamed_response")):
                                    if content:
                                        yield f"data: {json.dumps({'type': 'token', 'content': content})}\n\n"
                                print("--- [Tool Assistant End] 发送完成 ---")
                                ai_response_content = content
                    
                        # 捕获数据调研结束（新增）
                        if node_name == "data_scout":
                            output = _chain_end_output_as_dict(event)
                            # 检查是否有 next_node 为 end（表示需要等待用户回复）
                            if output.get("next_node") == "end":
                                messages = output.get("messages", [])
                                if messages:
                                    last_msg = messages[-1]
                                    content = ""
                                    if isinstance(last_msg, dict):
                                        content = last_msg.get('content', '')
                                    elif hasattr(last_msg, 'content'):
                                        content = last_msg.content
                                    else:
                                        content = str(last_msg)
                                    
                                    # 使用节点名称 + 内容哈希作为去重键
                                    dedup_key = f"data_scout:{hash(content)}"
                                    
                                    # 检查是否已处理过此内容
                                    if dedup_key in processed_events:
                                        print(f"--- [Data Scout End] 内容已处理，跳过重复发送 ---")
                                        continue
                                    
                                    # 标记为已处理
                                    processed_events.add(dedup_key)
                                    
                                    print(f"--- [Data Scout End] 开始发送数据摘要，长度: {len(content)} 字 ---")
                                    if not bool(output.get("streamed_response")):
                                        if content:
                                            yield f"data: {json.dumps({'type': 'token', 'content': content})}\n\n"
                                    print(f"--- [Data Scout End] 发送完成 ---")
                                    
                                    # 保存 AI 回复
                                    ai_response_content = content

                        # 捕获 R1 的思维链
                        if node_name == "risk_manager":
                            output = _chain_end_output_as_dict(event)
                            print(f"--- [DEBUG chat.py] Risk Manager output 类型: {type(output)} ---")
                            print(f"--- [DEBUG chat.py] Risk Manager output keys: {output.keys() if isinstance(output, dict) else 'Not a dict'} ---")
                            
                            if isinstance(output, dict):
                                reasoning_content = output.get('reasoning_chain', '')
                                print(f"--- [DEBUG chat.py] reasoning_chain 内容: {reasoning_content[:100] if reasoning_content else 'Empty'}... ---")
                                
                                if reasoning_content:
                                    print(f"--- [Node End] Risk Manager 审计完成，开始发送思维链，长度: {len(reasoning_content)} 字 ---")
                                    # 发送一次性思维链，避免字符级延迟
                                    yield f"data: {json.dumps({'type': 'thought', 'content': reasoning_content})}\n\n"
                                    print(f"--- [Risk Manager] 思维链发送完成 ---")
                                else:
                                    print(f"--- [WARNING] reasoning_chain 为空！ ---")

                        # ==================== 【关键修改区】 ====================
                        # 捕获 Editor 结束：这是全流程的终点
                        if node_name == "editor":
                            output = _chain_end_output_as_dict(event)

                            # 1. 获取量化数据
                            quant_results = output.get("quant_results")

                            # 2. 获取完整研报文字 (双重保险逻辑)
                            # 【优先】直接拿我们在 nodes.py 里显式返回的 full_report 字段
                            full_report = output.get("full_report", "")

                            # 【兜底】如果显式字段没拿到，再去遍历 messages 列表挖掘
                            if not full_report:
                                messages = output.get("messages", [])
                                if messages:
                                    last_msg = messages[-1]
                                    # 兼容性处理：LangChain 消息可能是 Object 也可能是 Dict
                                    if isinstance(last_msg, dict):
                                        full_report = last_msg.get('content', '')
                                    elif hasattr(last_msg, 'content'):
                                        full_report = last_msg.content
                                    else:
                                        full_report = str(last_msg)

                            # 3. 调试打印：让你在后端终端能确信拿到了数据
                            print(f"--- [DEBUG Backend] 成功抓取研报全文，长度: {len(full_report)} 字 ---")
                            # ----------------------------------------------------

                            # 发送“图表+全文”的超级结束包
                            result_payload = {
                                'type': 'final_data',
                                'quant_results': quant_results,
                                'full_report': full_report,  # <--- 确保传给前端
                                'status': 'completed'
                            }
                            print(f"--- [Final] Editor 撰写完毕，已推送【图表 + 全文】 ---")
                            yield f"data: {json.dumps(result_payload)}\n\n"
                    
                        # 捕获 News Summarizer 结束：新闻摘要快速通道（新增）
                        if node_name == "news_summarizer":
                            output = _chain_end_output_as_dict(event)
                            
                            # 获取新闻摘要内容
                            full_report = output.get("full_report", "")
                            
                            if not full_report:
                                messages = output.get("messages", [])
                                if messages:
                                    last_msg = messages[-1]
                                    if isinstance(last_msg, dict):
                                        full_report = last_msg.get('content', '')
                                    elif hasattr(last_msg, 'content'):
                                        full_report = last_msg.content
                                    else:
                                        full_report = str(last_msg)
                            
                            print(f"--- [DEBUG Backend] 新闻摘要完成，长度: {len(full_report)} 字 ---")
                            
                            # 发送新闻摘要结束包（不包含图表）
                            result_payload = {
                                'type': 'final_data',
                                'quant_results': None,  # 新闻类问题不需要图表
                                'full_report': full_report,
                                'status': 'completed'
                            }
                            print(f"--- [Final] News Summarizer 完成，已推送新闻摘要 ---")
                            yield f"data: {json.dumps(result_payload)}\n\n"
                            
                            # 保存 AI 回复到数据库
                            ai_response_content = full_report
                            ai_quant_data = None

                # 累积思考内容
                if kind == "on_chain_end" and event.get("metadata", {}).get("langgraph_node") == "risk_manager":
                    output = _chain_end_output_as_dict(event)
                    if output:
                        ai_thought_content = output.get('reasoning_chain', '')
                
                # 累积量化数据与研报正文（与上方 editor 分支同一套 full_report 解析，避免只落在 messages 时落库为空）
                if kind == "on_chain_end" and event.get("metadata", {}).get("langgraph_node") == "editor":
                    output = _chain_end_output_as_dict(event)
                    if output:
                        quant_results = output.get("quant_results")
                        if quant_results:
                            ai_quant_data = json.dumps(quant_results)
                        full_report = (output.get("full_report") or "").strip()
                        if not full_report:
                            messages = output.get("messages", [])
                            if messages:
                                last_msg = messages[-1]
                                if isinstance(last_msg, dict):
                                    full_report = (last_msg.get("content") or "").strip()
                                elif hasattr(last_msg, "content"):
                                    full_report = (last_msg.content or "").strip()
                                else:
                                    full_report = str(last_msg).strip()
                        if full_report:
                            ai_response_content = full_report
            
            # 流式处理完成后，保存 AI 回复到数据库
            if session_id and ai_response_content:
                try:
                    ai_message = ChatMessage(
                        session_id=session_id,
                        role="assistant",
                        content=ai_response_content,
                        thought=ai_thought_content if ai_thought_content else None,
                        quant_data=ai_quant_data
                    )
                    db.add(ai_message)
                    async with aperf_block("db.commit_assistant_message", rid=rid):
                        await db.commit()
                    print(f"[SUCCESS] AI response saved to session {session_id}")
                except Exception as e:
                    print(f"[WARNING] Failed to save AI response: {e}")

        except Exception as e:
            error_detail = str(e)
            print(f"!!! [Graph Execution Error]: \n{traceback.format_exc()}")

            friendly_msg = "系统执行出错，请稍后重试"
            if "402" in error_detail or "balance" in error_detail.lower():
                friendly_msg = "API 余额不足，请检查账户额度"
            elif "401" in error_detail:
                friendly_msg = "API Key 校验失败"

            # 前端只接收友好错误，避免把内部堆栈/敏感信息透出
            yield f"data: {json.dumps({'type': 'error', 'content': friendly_msg})}\n\n"

        finally:
            # 循环结束，取消未完成任务（若已创建）
            try:
                t1 = locals().get("next_event_task")
                if isinstance(t1, asyncio.Task):
                    t1.cancel()
            except Exception:
                pass
            try:
                t2 = locals().get("next_chunk_task")
                if isinstance(t2, asyncio.Task):
                    t2.cancel()
            except Exception:
                pass
            # 清理队列，避免积累
            remove_stream_queue(rid)
            if ltm_fold_ctx:
                sid, first_wid, lwm = ltm_fold_ctx
                schedule_ltm_fold(sid, first_wid, lwm)

    return StreamingResponse(event_generator(), media_type="text/event-stream")