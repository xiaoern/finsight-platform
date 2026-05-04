"""
命令行脚本：在 PostgreSQL 中启用 pgvector，并创建知识库文档/分块等向量表结构。

运行方式: python init_pgvector.py
"""
import asyncio
import asyncpg
from app.core.config import settings
from app.core.database import engine, Base
from app.models.knowledge import KnowledgeDocument, KnowledgeChunk

async def init_pgvector():
    """初始化 pgvector 扩展"""
    # 从 DATABASE_URL 提取连接参数
    # 格式: postgresql+asyncpg://user:pass@host:port/dbname
    db_url = settings.DATABASE_URL.replace("postgresql+asyncpg://", "")
    
    # 解析连接信息
    if "@" in db_url:
        auth, rest = db_url.split("@")
        user, password = auth.split(":")
        host_port, dbname = rest.split("/")
        host, port = host_port.split(":") if ":" in host_port else (host_port, "5432")
    else:
        raise ValueError("Invalid DATABASE_URL format")
    
    print(f"[Init] Connecting to PostgreSQL at {host}:{port}/{dbname}")
    
    # 使用 asyncpg 直接连接（用于执行 CREATE EXTENSION）
    conn = await asyncpg.connect(
        host=host,
        port=int(port),
        user=user,
        password=password,
        database=dbname
    )
    
    try:
        # 启用 pgvector 扩展
        print("[Init] Creating pgvector extension...")
        await conn.execute("CREATE EXTENSION IF NOT EXISTS vector;")
        print("[Init] ✅ pgvector extension created successfully")
        
    finally:
        await conn.close()
    
    # 使用 SQLAlchemy 创建表
    print("[Init] Creating knowledge base tables...")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    
    print("[Init] ✅ Knowledge base tables created successfully")
    print("[Init] Tables: knowledge_documents, knowledge_chunks")

if __name__ == "__main__":
    asyncio.run(init_pgvector())






