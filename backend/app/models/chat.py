"""聊天相关 ORM：会话、消息、会话级长期记忆摘要块（SQLAlchemy + Postgres）。"""
from sqlalchemy import Column, String, Text, DateTime, ForeignKey, Integer
from sqlalchemy.sql import func
from app.core.database import Base
from pgvector.sqlalchemy import Vector
import uuid


class ChatSession(Base):
    """聊天会话表"""
    __tablename__ = "chat_sessions"

    session_id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    user_id = Column(String(100), nullable=True, index=True)  # 暂时可为空，后续可接入用户系统
    title = Column(String(200), nullable=False, default="新对话")
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    updated_at = Column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now())
    # 长期记忆水位：id 小于等于该值的会话内消息已沉淀为摘要块（session_memory_chunks）
    ltm_watermark_message_id = Column(Integer, nullable=False, server_default="0", default=0)


class ChatMessage(Base):
    """聊天消息表"""
    __tablename__ = "chat_messages"

    id = Column(Integer, primary_key=True, autoincrement=True)
    session_id = Column(String(36), ForeignKey("chat_sessions.session_id", ondelete="CASCADE"), nullable=False, index=True)
    role = Column(String(20), nullable=False)  # 'user' 或 'assistant'
    content = Column(Text, nullable=False)
    thought = Column(Text, nullable=True)  # 存储 R1 推理过程
    quant_data = Column(Text, nullable=True)  # 存储量化数据 JSON
    created_at = Column(DateTime(timezone=True), server_default=func.now())


class SessionMemoryChunk(Base):
    """会话级长期记忆：被挤出工作记忆的对话经摘要后入库，供向量检索注入 <History>"""

    __tablename__ = "session_memory_chunks"

    id = Column(Integer, primary_key=True, autoincrement=True)
    session_id = Column(
        String(36),
        ForeignKey("chat_sessions.session_id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    summary_text = Column(Text, nullable=False)
    embedding = Column(Vector(1536), nullable=False)
    source_min_message_id = Column(Integer, nullable=True)
    source_max_message_id = Column(Integer, nullable=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now())






