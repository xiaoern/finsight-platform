"""知识库 ORM：上传文档元数据、分块与向量（pgvector）、父子块与财报维度等字段。"""
from sqlalchemy import Column, Integer, String, Text, DateTime, Float, ForeignKey
from sqlalchemy.dialects.postgresql import ARRAY
from sqlalchemy.sql import func
from app.core.database import Base
from pgvector.sqlalchemy import Vector

class KnowledgeDocument(Base):
    """知识库文档表 - 存储上传的文档元数据"""
    __tablename__ = "knowledge_documents"
    
    id = Column(Integer, primary_key=True, index=True)
    filename = Column(String(255), nullable=False)
    file_type = Column(String(50), nullable=False)  # pdf, txt
    file_size = Column(Integer)  # 文件大小（字节）
    upload_time = Column(DateTime(timezone=True), server_default=func.now())
    total_chunks = Column(Integer, default=0)  # 分块数量
    description = Column(Text, nullable=True)  # 文档描述
    knowledge_base_name = Column(String(100), nullable=False, default="default", index=True)  # 知识库名称
    fiscal_year = Column(Integer, nullable=True, index=True)  # 财报年度（从文件名/正文推断，可空）


class KnowledgeChunk(Base):
    """知识库分块表 - 存储文档分块和向量"""
    __tablename__ = "knowledge_chunks"
    
    id = Column(Integer, primary_key=True, index=True)
    document_id = Column(Integer, nullable=False, index=True)  # 关联文档ID
    chunk_index = Column(Integer, nullable=False)  # 分块序号
    content = Column(Text, nullable=False)  # 分块文本内容
    embedding = Column(Vector(1536))  # OpenAI text-embedding-3-small 的向量维度
    fiscal_year = Column(Integer, nullable=True, index=True)  # 与文档一致，便于 WHERE 过滤
    section = Column(String(64), nullable=True, index=True)  # balance_sheet / notes / ...
    chunk_metadata = Column(Text, nullable=True)  # JSON：heading、keywords 等
    # 父子块：子行存向量用于检索；父行 content 为完整块、embedding 为空。子行 parent_chunk_id 指向父行。
    parent_chunk_id = Column(
        Integer,
        ForeignKey("knowledge_chunks.id", ondelete="CASCADE"),
        nullable=True,
        index=True,
    )
    created_at = Column(DateTime(timezone=True), server_default=func.now())

