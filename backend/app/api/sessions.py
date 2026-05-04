"""会话 REST API：创建/列表/重命名/删除对话会话及 messages，与 chat 表对接。"""
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, desc
from app.core.database import get_db
from app.models.chat import ChatSession, ChatMessage
from pydantic import BaseModel
from typing import List, Optional
from datetime import datetime, timezone
import uuid

router = APIRouter()


# ==================== Pydantic 模型 ====================
class SessionCreate(BaseModel):
    title: Optional[str] = "新对话"
    user_id: Optional[str] = None


class SessionResponse(BaseModel):
    session_id: str
    user_id: Optional[str]
    title: str
    created_at: datetime
    updated_at: datetime

    class Config:
        from_attributes = True


class MessageResponse(BaseModel):
    id: int
    session_id: str
    role: str
    content: str
    thought: Optional[str]
    quant_data: Optional[str]
    created_at: datetime

    class Config:
        from_attributes = True


class MessageCreate(BaseModel):
    session_id: str
    role: str
    content: str
    thought: Optional[str] = None
    quant_data: Optional[str] = None


# ==================== API 路由 ====================

@router.post("/sessions", response_model=SessionResponse)
async def create_session(
    session_data: SessionCreate,
    db: AsyncSession = Depends(get_db)
):
    """创建新会话"""
    new_session = ChatSession(
        session_id=str(uuid.uuid4()),
        user_id=session_data.user_id,
        title=session_data.title or "新对话"
    )
    db.add(new_session)
    await db.commit()
    await db.refresh(new_session)
    return new_session


@router.get("/sessions", response_model=List[SessionResponse])
async def get_sessions(
    user_id: Optional[str] = None,
    db: AsyncSession = Depends(get_db)
):
    """获取会话列表（按更新时间倒序）"""
    query = select(ChatSession).order_by(desc(ChatSession.updated_at))
    
    if user_id:
        query = query.where(ChatSession.user_id == user_id)
    
    result = await db.execute(query)
    sessions = result.scalars().all()
    return sessions


@router.get("/sessions/{session_id}/messages", response_model=List[MessageResponse])
async def get_session_messages(
    session_id: str,
    db: AsyncSession = Depends(get_db)
):
    """获取某个会话的所有消息"""
    # 先检查会话是否存在
    session_result = await db.execute(
        select(ChatSession).where(ChatSession.session_id == session_id)
    )
    session = session_result.scalar_one_or_none()
    
    if not session:
        raise HTTPException(status_code=404, detail="会话不存在")
    
    # 获取消息列表
    messages_result = await db.execute(
        select(ChatMessage)
        .where(ChatMessage.session_id == session_id)
        .order_by(ChatMessage.created_at)
    )
    messages = messages_result.scalars().all()
    return messages


@router.post("/sessions/{session_id}/messages", response_model=MessageResponse)
async def save_message(
    session_id: str,
    message_data: MessageCreate,
    db: AsyncSession = Depends(get_db)
):
    """保存消息到会话"""
    # 检查会话是否存在
    session_result = await db.execute(
        select(ChatSession).where(ChatSession.session_id == session_id)
    )
    session = session_result.scalar_one_or_none()
    
    if not session:
        raise HTTPException(status_code=404, detail="会话不存在")
    
    # 创建消息
    new_message = ChatMessage(
        session_id=session_id,
        role=message_data.role,
        content=message_data.content,
        thought=message_data.thought,
        quant_data=message_data.quant_data
    )
    db.add(new_message)
    
    # 更新会话的 updated_at 时间（timezone-aware UTC → JSON 含偏移，前端可正确换算本地时区）
    session.updated_at = datetime.now(timezone.utc)
    
    # 如果是用户的第一条消息，自动更新会话标题
    if message_data.role == "user" and session.title == "新对话":
        # 取前30个字符作为标题，更容易识别
        session.title = message_data.content[:30] + ("..." if len(message_data.content) > 30 else "")
    
    await db.commit()
    await db.refresh(new_message)
    return new_message


@router.delete("/sessions/{session_id}")
async def delete_session(
    session_id: str,
    db: AsyncSession = Depends(get_db)
):
    """删除会话（级联删除消息）"""
    session_result = await db.execute(
        select(ChatSession).where(ChatSession.session_id == session_id)
    )
    session = session_result.scalar_one_or_none()
    
    if not session:
        raise HTTPException(status_code=404, detail="会话不存在")
    
    await db.delete(session)
    await db.commit()
    return {"message": "会话已删除"}


@router.patch("/sessions/{session_id}/title")
async def update_session_title(
    session_id: str,
    title: str,
    db: AsyncSession = Depends(get_db)
):
    """更新会话标题"""
    session_result = await db.execute(
        select(ChatSession).where(ChatSession.session_id == session_id)
    )
    session = session_result.scalar_one_or_none()
    
    if not session:
        raise HTTPException(status_code=404, detail="会话不存在")
    
    session.title = title
    await db.commit()
    return {"message": "标题已更新", "title": title}

