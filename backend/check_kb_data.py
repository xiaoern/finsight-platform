"""一次性检查脚本：统计 knowledge 文档/分块数量、库名与文档列表，用于本地数据核对。"""
import asyncio
from sqlalchemy import text
from app.core.database import get_db

async def check_data():
    async for db in get_db():
        try:
            # 检查文档数量
            result = await db.execute(text('SELECT COUNT(*) FROM knowledge_documents'))
            doc_count = result.scalar()
            print(f'[Documents] Total: {doc_count}')
            
            # 检查分块数量
            result = await db.execute(text('SELECT COUNT(*) FROM knowledge_chunks'))
            chunk_count = result.scalar()
            print(f'[Chunks] Total: {chunk_count}')
            
            # 检查知识库名称
            result = await db.execute(text('SELECT DISTINCT knowledge_base_name FROM knowledge_documents'))
            kb_names = [row[0] for row in result.fetchall()]
            print(f'[Knowledge Bases] List: {kb_names}')
            
            # 检查文档详情（含上传时间，与已移除的 check_kb.py 信息对齐）
            result = await db.execute(text(
                'SELECT id, filename, knowledge_base_name, total_chunks, upload_time '
                'FROM knowledge_documents ORDER BY upload_time DESC NULLS LAST'
            ))
            docs = result.fetchall()
            print('\n[Document Details]:')
            for doc in docs:
                print(f'  ID={doc[0]} | File={doc[1]} | KB={doc[2]} | Chunks={doc[3]} | Uploaded={doc[4]}')
            
            # 检查是否有 embedding
            result = await db.execute(text('SELECT COUNT(*) FROM knowledge_chunks WHERE embedding IS NOT NULL'))
            embedded_count = result.scalar()
            print(f'\n[Embeddings] Chunks with vectors: {embedded_count}')
            
            # 检查第一个分块的内容
            result = await db.execute(text('SELECT content FROM knowledge_chunks LIMIT 1'))
            first_chunk = result.scalar()
            if first_chunk:
                print(f'\n[First Chunk Preview]: {first_chunk[:200]}...')
            
        finally:
            await db.close()
        break

if __name__ == '__main__':
    asyncio.run(check_data())

