"""SQLAlchemy 异步引擎、Session 工厂、ORM 基类与 FastAPI 用的 get_db 依赖。"""
from sqlalchemy.ext.asyncio import create_async_engine, async_sessionmaker, AsyncSession
from sqlalchemy.orm import DeclarativeBase
from app.core.config import settings

# 创建异步引擎（echo 见 SQLALCHEMY_ECHO，默认关闭以避免打印大参数拖慢检索）
engine = create_async_engine(settings.DATABASE_URL, echo=settings.SQLALCHEMY_ECHO)

# 异步 Session 工厂
AsyncSessionLocal = async_sessionmaker(
    bind=engine,
    class_=AsyncSession,
    expire_on_commit=False
)

# 声明式基类
class Base(DeclarativeBase):
    pass

# 数据库依赖注入项
async def get_db():
    async with AsyncSessionLocal() as session:
        yield session