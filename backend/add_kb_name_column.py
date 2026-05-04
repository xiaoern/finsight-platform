"""
命令行迁移：为已有知识库相关表添加 knowledge_base_name 列，支持多命名空间知识库。

运行方式: python add_kb_name_column.py
"""
import asyncio
import asyncpg
from app.core.config import settings

async def add_kb_name_column():
    """添加 knowledge_base_name 字段"""
    # 从 DATABASE_URL 提取连接参数
    db_url = settings.DATABASE_URL.replace("postgresql+asyncpg://", "")
    
    if "@" in db_url:
        auth, rest = db_url.split("@")
        user, password = auth.split(":")
        host_port, dbname = rest.split("/")
        host, port = host_port.split(":") if ":" in host_port else (host_port, "5432")
    else:
        raise ValueError("Invalid DATABASE_URL format")
    
    print(f"[Migration] Connecting to PostgreSQL at {host}:{port}/{dbname}")
    
    conn = await asyncpg.connect(
        host=host,
        port=int(port),
        user=user,
        password=password,
        database=dbname
    )
    
    try:
        # 检查字段是否已存在
        check_sql = """
        SELECT column_name 
        FROM information_schema.columns 
        WHERE table_name='knowledge_documents' AND column_name='knowledge_base_name';
        """
        result = await conn.fetch(check_sql)
        
        if result:
            print("[Migration] ✅ knowledge_base_name 字段已存在，无需添加")
        else:
            print("[Migration] 添加 knowledge_base_name 字段...")
            await conn.execute("""
                ALTER TABLE knowledge_documents 
                ADD COLUMN knowledge_base_name VARCHAR(100) NOT NULL DEFAULT 'default';
            """)
            
            print("[Migration] 创建索引...")
            await conn.execute("""
                CREATE INDEX idx_knowledge_base_name 
                ON knowledge_documents(knowledge_base_name);
            """)
            
            print("[Migration] ✅ 迁移完成！")
        
    finally:
        await conn.close()

if __name__ == "__main__":
    asyncio.run(add_kb_name_column())






