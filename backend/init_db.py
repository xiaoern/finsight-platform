"""
命令行脚本：根据 ORM 元数据创建聊天会话、消息与长期记忆相关表（开发/初装库）。

运行方式: python init_db.py
"""
import asyncio
from app.core.database import engine, Base
from app.models.chat import ChatSession, ChatMessage, SessionMemoryChunk


async def init_database():
    """创建所有表"""
    async with engine.begin() as conn:
        # 删除所有表（开发环境使用，生产环境请谨慎）
        # await conn.run_sync(Base.metadata.drop_all)

        # 创建所有表
        await conn.run_sync(Base.metadata.create_all)

    print("Database tables created successfully!")
    print("Created tables:")
    print("  - chat_sessions")
    print("  - chat_messages")
    print("  - session_memory_chunks")


if __name__ == "__main__":
    asyncio.run(init_database())

