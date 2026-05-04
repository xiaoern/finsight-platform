"""
知识库 HTTP API：文档上传、列表、按库检索与元数据管理，委托 knowledge_service 完成业务。
"""
import os
import uuid
from fastapi import APIRouter, UploadFile, File, Depends, HTTPException, Form
from fastapi.responses import JSONResponse
from sqlalchemy.ext.asyncio import AsyncSession
from app.core.database import get_db
from app.services.knowledge import knowledge_service

router = APIRouter(prefix="/knowledge", tags=["knowledge"])

# 上传文件临时存储目录
UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)


@router.post("/upload")
async def upload_document(
    file: UploadFile = File(...),
    knowledge_base_name: str = Form("default"),
    db: AsyncSession = Depends(get_db)
):
    """
    上传知识库文档（PDF 或 TXT）
    """
    print(f"[Upload API] 收到上传请求，知识库名称: {knowledge_base_name}")
    
    # 1. 验证文件类型
    file_ext = file.filename.split(".")[-1].lower()
    if file_ext not in ["pdf", "txt"]:
        raise HTTPException(status_code=400, detail="仅支持 PDF 和 TXT 文件")
    
    # 2. 保存文件到临时目录
    file_id = str(uuid.uuid4())
    file_path = os.path.join(UPLOAD_DIR, f"{file_id}.{file_ext}")
    
    try:
        # 异步写入文件
        with open(file_path, "wb") as f:
            content = await file.read()
            f.write(content)
        
        file_size = len(content)
        
        # 3. 处理文档（解析、分块、向量化、存储）
        result = await knowledge_service.process_document(
            file_path=file_path,
            filename=file.filename,
            file_type=file_ext,
            file_size=file_size,
            db=db,
            knowledge_base_name=knowledge_base_name
        )
        
        return JSONResponse(content={
            "status": "success",
            "message": "文档上传成功",
            "data": result
        })
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"文档处理失败: {str(e)}")
    
    finally:
        # 清理临时文件
        if os.path.exists(file_path):
            os.remove(file_path)


@router.get("/documents")
async def list_documents(
    knowledge_base_name: str = None,
    db: AsyncSession = Depends(get_db)
):
    """
    获取所有已上传的文档列表
    """
    try:
        documents = await knowledge_service.get_all_documents(db, knowledge_base_name)
        return JSONResponse(content={
            "status": "success",
            "data": documents
        })
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"获取文档列表失败: {str(e)}")


@router.get("/knowledge-bases")
async def list_knowledge_bases(db: AsyncSession = Depends(get_db)):
    """
    获取所有知识库名称列表
    """
    try:
        kb_names = await knowledge_service.get_knowledge_bases(db)
        print(f"[KB List API] 返回知识库列表: {kb_names}")
        return JSONResponse(content={
            "status": "success",
            "data": kb_names
        })
    except Exception as e:
        print(f"[KB List API] 错误: {str(e)}")
        raise HTTPException(status_code=500, detail=f"获取知识库列表失败: {str(e)}")


@router.delete("/documents/{document_id}")
async def delete_document(document_id: int, db: AsyncSession = Depends(get_db)):
    """
    删除指定文档
    """
    try:
        await knowledge_service.delete_document(document_id, db)
        return JSONResponse(content={
            "status": "success",
            "message": "文档删除成功"
        })
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"删除文档失败: {str(e)}")


@router.post("/search")
async def search_knowledge(
    query: str,
    top_k: int = 5,
    knowledge_base_name: str = None,
    db: AsyncSession = Depends(get_db)
):
    """
    知识库检索（用于测试）
    """
    try:
        results = await knowledge_service.search_similar_chunks(query, db, top_k, knowledge_base_name)
        return JSONResponse(content={
            "status": "success",
            "query": query,
            "results": results
        })
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"检索失败: {str(e)}")

