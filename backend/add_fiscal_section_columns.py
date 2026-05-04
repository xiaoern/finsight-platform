"""
命令行迁移：为知识库表添加 fiscal_year、section 等字段，用于财报按年/章节过滤检索。

运行: python add_fiscal_section_columns.py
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

        if not await col_exists("knowledge_documents", "fiscal_year"):
            print("[Migration] knowledge_documents.fiscal_year ...")
            await conn.execute(
                "ALTER TABLE knowledge_documents ADD COLUMN fiscal_year INTEGER NULL;"
            )
            await conn.execute(
                "CREATE INDEX IF NOT EXISTS ix_knowledge_documents_fiscal_year "
                "ON knowledge_documents (fiscal_year);"
            )

        if not await col_exists("knowledge_chunks", "fiscal_year"):
            print("[Migration] knowledge_chunks.fiscal_year ...")
            await conn.execute(
                "ALTER TABLE knowledge_chunks ADD COLUMN fiscal_year INTEGER NULL;"
            )
            await conn.execute(
                "CREATE INDEX IF NOT EXISTS ix_knowledge_chunks_fiscal_year "
                "ON knowledge_chunks (fiscal_year);"
            )

        if not await col_exists("knowledge_chunks", "section"):
            print("[Migration] knowledge_chunks.section ...")
            await conn.execute(
                "ALTER TABLE knowledge_chunks ADD COLUMN section VARCHAR(64) NULL;"
            )
            await conn.execute(
                "CREATE INDEX IF NOT EXISTS ix_knowledge_chunks_section "
                "ON knowledge_chunks (section);"
            )

        print("[Migration] OK: fiscal_year / section columns ready (skipped if already exist).")
    finally:
        await conn.close()


if __name__ == "__main__":
    asyncio.run(migrate())
