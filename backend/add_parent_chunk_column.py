"""
命令行迁移：为 knowledge_chunks 增加 parent_chunk_id，支撑父子块（Parent Document）检索。

父行：完整段落文本，embedding 为 NULL，parent_chunk_id 为 NULL
子行：短文本 + 向量，parent_chunk_id 指向父行

运行: python add_parent_chunk_column.py
"""
import asyncio
import asyncpg
from app.core.config import settings


async def migrate():
    db_url = settings.DATABASE_URL.replace("postgresql+asyncpg://", "")
    if "@" in db_url:
        auth, rest = db_url.split("@")
        user, password = auth.split(":")
        host_port, dbname = rest.split("/")
        host, port = host_port.split(":") if ":" in host_port else (host_port, "5432")
    else:
        raise ValueError("Invalid DATABASE_URL format")

    conn = await asyncpg.connect(
        host=host, port=int(port), user=user, password=password, database=dbname
    )
    try:

        async def col_exists(table: str, col: str) -> bool:
            r = await conn.fetch(
                """
                SELECT 1 FROM information_schema.columns
                WHERE table_name=$1 AND column_name=$2
                """,
                table,
                col,
            )
            return bool(r)

        if not await col_exists("knowledge_chunks", "parent_chunk_id"):
            print("[Migration] knowledge_chunks.parent_chunk_id ...")
            await conn.execute(
                """
                ALTER TABLE knowledge_chunks
                ADD COLUMN parent_chunk_id INTEGER NULL
                REFERENCES knowledge_chunks(id) ON DELETE CASCADE;
                """
            )
            await conn.execute(
                "CREATE INDEX IF NOT EXISTS ix_knowledge_chunks_parent_chunk_id "
                "ON knowledge_chunks (parent_chunk_id);"
            )

        print("[Migration] OK: parent_chunk_id ready (skipped if already exist).")
    finally:
        await conn.close()


if __name__ == "__main__":
    asyncio.run(migrate())
