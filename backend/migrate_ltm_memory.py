"""
命令行迁移：为已有库增加会话长期记忆水位列与 session_memory_chunks 表（新库可仅 init_db）。

运行: 在 backend 目录下
  python migrate_ltm_memory.py
"""
import asyncio

from sqlalchemy import text

from app.core.database import engine


async def main():
    stmts = [
        text(
            "ALTER TABLE chat_sessions ADD COLUMN IF NOT EXISTS "
            "ltm_watermark_message_id INTEGER NOT NULL DEFAULT 0"
        ),
        text(
            """
            CREATE TABLE IF NOT EXISTS session_memory_chunks (
                id SERIAL PRIMARY KEY,
                session_id VARCHAR(36) NOT NULL REFERENCES chat_sessions(session_id) ON DELETE CASCADE,
                summary_text TEXT NOT NULL,
                embedding vector(1536) NOT NULL,
                source_min_message_id INTEGER,
                source_max_message_id INTEGER,
                created_at TIMESTAMPTZ DEFAULT now()
            )
            """
        ),
        text(
            "CREATE INDEX IF NOT EXISTS ix_session_memory_chunks_session_id "
            "ON session_memory_chunks (session_id)"
        ),
    ]
    async with engine.begin() as conn:
        for s in stmts:
            await conn.execute(s)
    print("migrate_ltm_memory: OK")


if __name__ == "__main__":
    asyncio.run(main())
