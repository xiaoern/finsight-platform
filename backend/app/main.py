"""FinSight 后端入口：FastAPI 应用、CORS、/api 路由与 LangGraph 生命周期挂载。"""
import os

# Windows + conda + MKL/PyTorch 场景常见：libiomp5md.dll 重复初始化导致进程直接退出
# 这里用“仅当未设置时才设置”的方式，避免覆盖用户显式配置。
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import sys
from pathlib import Path
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from contextlib import asynccontextmanager
from app.core.config import settings
from app.core.perf import perf_enabled
# 1. 导入你的聊天接口路由器
from app.api.chat import router as chat_router
from app.api.sessions import router as sessions_router
from app.api.knowledge import router as knowledge_router
from app.api.tool import router as tool_router
from app.agents.graph import init_graph, cleanup_graph
from app.services.knowledge import warm_kb_cross_encoder
from app.core.skill_loader import store as skill_store
from app.core.agent_loader import store as agent_store


@asynccontextmanager
async def lifespan(app: FastAPI):
    """应用生命周期管理：启动时编译 LangGraph，关闭时释放。"""
    print(f"[Startup] python={sys.executable} | version={sys.version.split()[0]}")
    print(
        f"[Startup] PERF: FINSIGHT_PERF={os.getenv('FINSIGHT_PERF')!r} enabled={perf_enabled()}"
    )
    print("[Startup] Initializing LangGraph workflow...")
    try:
        await init_graph()
        print("[Startup] LangGraph workflow initialized successfully")
    except Exception as e:
        print(f"[Startup Error] Failed to initialize graph: {e}")
        raise

    # 预热：加载 SKILL.md 技能（尽早暴露解析/重复命名/handler 缺失等问题）
    try:
        skill_store.reload()
        print(f"[Startup] SkillMD loaded: {len(skill_store.list())} skills")
    except Exception as e:
        print(f"[Startup Error] SkillMD load failed: {e}")
        raise

    # 预热：加载 AGENT.md 角色（尽早暴露 roles 缺失/技能权限配置错误等问题）
    try:
        agent_store.reload()
        print(f"[Startup] AgentMD loaded: {len(agent_store._agents)} roles")
    except Exception as e:
        print(f"[Startup Error] AgentMD load failed: {e}")
        raise

    # 预热：把 Cross-Encoder 下载/加载移到启动阶段，避免首请求变慢
    try:
        await warm_kb_cross_encoder()
    except Exception as e:
        print(f"[Startup Warning] Cross-Encoder warmup skipped: {e}")

    yield

    print("[Shutdown] Application is shutting down...")
    try:
        await cleanup_graph()
        print("[Shutdown] Graph cleaned up successfully")
    except Exception as e:
        print(f"[Shutdown Error] Failed to cleanup graph: {e}")

app = FastAPI(title=settings.PROJECT_NAME, lifespan=lifespan)

# 静态文件：导出文档等（backend/static/* -> /static/*）
_backend_root = Path(__file__).resolve().parents[1]
_static_root = _backend_root / "static"
(_static_root / "exports").mkdir(parents=True, exist_ok=True)
app.mount("/static", StaticFiles(directory=str(_static_root)), name="static")

# 2. 开启跨域权限 (必须加在 include_router 之前)
app.add_middleware(
    CORSMiddleware,
    # 允许前端 3000 端口访问（避免 allow_origins="*" + allow_credentials=true 的浏览器兼容问题）
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 3. 注册接口，并统一加上 /api 前缀
app.include_router(chat_router, prefix="/api")
app.include_router(sessions_router, prefix="/api")
app.include_router(knowledge_router, prefix="/api")
app.include_router(tool_router, prefix="/api")

@app.get("/health")
async def health_check():
    return {"status": "healthy", "database": "connected"}

if __name__ == "__main__":
    import uvicorn
    # 确保路径指向正确
    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=True)