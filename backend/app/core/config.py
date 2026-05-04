"""应用配置：从环境变量加载数据库、Redis、LLM、知识库检索与各 API Key 等设置。"""
from pydantic_settings import BaseSettings, SettingsConfigDict
from typing import Optional

class Settings(BaseSettings):
    PROJECT_NAME: str = "FinSight AI"
    DATABASE_URL: str
    # True 时 SQLAlchemy 在控制台打印每条 SQL（含超长 embedding 参数），I/O 开销大；不影响查询结果
    SQLALCHEMY_ECHO: bool = False
    REDIS_URL: str
    # 当前项目默认走 DeepSeek（OpenAI 兼容接口）。
    LLM_PROVIDER: str = "deepseek"  # deepseek|minimax

    # DeepSeek（OpenAI 兼容，当前默认）
    DEEPSEEK_API_KEY: Optional[str] = None
    DEEPSEEK_BASE_URL: str = "https://api.zhizengzeng.com/v1"

    # MiniMax（OpenAI 兼容，可选备用）
    MINIMAX_API_KEY: Optional[str] = None
    MINIMAX_BASE_URL: str = "https://api.minimax.io/v1"
    MINIMAX_MODEL_CHAT: str = "MiniMax-M2.7"
    MINIMAX_MODEL_REASONER: str = "MiniMax-M2.7"

    # DeepSeek 模型名（仅在 LLM_PROVIDER=deepseek 时使用）
    DEEPSEEK_MODEL_CHAT: str = "deepseek-chat"
    DEEPSEEK_MODEL_REASONER: str = "deepseek-reasoner"

    # 当前默认走 DeepSeek，同时保留 MiniMax 兼容分支。
    EMBEDDINGS_PROVIDER: str = "deepseek"  # deepseek|minimax
    DEEPSEEK_EMBEDDING_MODEL: str = "text-embedding-3-small"  # 仅在 EMBEDDINGS_PROVIDER=deepseek 时使用
    MINIMAX_EMBEDDING_MODEL: str = "embo-01"
    
    # 新闻 API Keys (可选)
    NEWSAPI_KEY: Optional[str] = None
    FINNHUB_KEY: Optional[str] = None

    # 对外可访问的后端根地址（用于生成静态导出文件的绝对下载链接）
    PUBLIC_BASE_URL: str = "http://localhost:8000"

    # 知识库检索：为 False 时不在 SQL 层按 section 过滤（仍可按 fiscal_year 过滤）
    KB_DISABLE_SECTION_FILTER: bool = False
    # Hybrid 融合：向量权重；关键词通道权重为 1 - 该值（略降以强化财报专有词 ILIKE 命中）
    KB_HYBRID_VECTOR_WEIGHT: float = 0.52
    # 关键词通道打分：bm25=候选池内 Okapi BM25（向量 Top-K ∪ ILIKE 召回）；lexical=原命中率+词频启发式
    KB_HYBRID_KEYWORD_METHOD: str = "bm25"
    # BM25 在单路候选上的文档 token 上限（防超长财报块拖慢纯 Python rank_bm25）
    KB_BM25_MAX_DOC_TOKENS: int = 6000
    KB_BM25_K1: float = 1.5
    KB_BM25_B: float = 0.75
    # 父子块：子块用于向量检索（约 200 token 量级，按字符近似）；父块为完整段落/表段供 LLM
    KB_CHILD_CHUNK_SIZE: int = 480
    KB_CHILD_CHUNK_OVERLAP: int = 100
    # 多子查询时：并行执行各路 hybrid（独立 DB 连接）+ 批量 embedding，显著降延迟且不改变融合/重排逻辑
    KB_PARALLEL_SUBQUERY_PATHS: bool = True
    # 初筛：向量/关键词 SQL LIMIT（扩大后再 Rerank 截断到 top_k）
    KB_INITIAL_RETRIEVAL_K: int = 32
    # 送入 Rerank 的父块 passage 上限（避免超长/超贵）
    KB_RERANK_POOL_MAX: int = 96
    # Rerank 粗筛：参与精排的候选上限 ≈ min(池长, max(top_k*倍数, 下限))
    KB_RERANK_POOL_TOP_K_MULT: int = 10
    KB_RERANK_POOL_MIN_CAP: int = 52
    # rerank: cohere | cross_encoder | flashrank | none | auto
    # auto：有 COHERE_API_KEY → cohere；否则若已安装 sentence-transformers → cross_encoder；否则 flashrank
    KB_RERANK_BACKEND: str = "auto"
    COHERE_API_KEY: Optional[str] = None
    COHERE_RERANK_MODEL: str = "rerank-multilingual-v3.0"
    COHERE_RERANK_TIMEOUT: float = 120.0
    # 本地多语 Cross-Encoder（中文财报友好，需 pip install sentence-transformers，首次会下载权重）
    KB_RERANK_CROSS_ENCODER_MODEL: str = "BAAI/bge-reranker-v2-m3"
    KB_RERANK_CROSS_ENCODER_MAX_LENGTH: int = 1024
    KB_RERANK_CROSS_ENCODER_MAX_PASSAGE_CHARS: int = 12000
    # Cross-Encoder 批大小：略增大可缩短 CPU 上 predict 总时间，不改变打分结果（仅受显存/内存限制）
    KB_RERANK_CROSS_ENCODER_BATCH: int = 16
    # auto 且无 Cohere 时，是否优先 Cross-Encoder（需依赖已安装）；False 则直接用 Flashrank
    KB_RERANK_AUTO_PREFER_CROSS_ENCODER: bool = True
    # Cohere 调用失败时是否再尝试 Cross-Encoder（有依赖时）
    KB_RERANK_COHERE_FALLBACK_CROSS_ENCODER: bool = True
    # Flashrank(ms-marco-TinyBERT) 在中文长篇财报上常出现「全员高分」、spread 极小，重排≈乱序；低于此阈值则回退 Hybrid 序
    KB_RERANK_FLASHRANK_MIN_SPREAD: float = 0.012
    # 多查询扩展：用当前 LLM provider 生成额外检索表述，再合并去重（增加延迟与费用）
    KB_MULTI_QUERY_ENABLED: bool = False
    KB_MULTI_QUERY_MODEL: str = "deepseek-chat"
    # 列举/分别/对比等多要点问法：即使未开 KB_MULTI_QUERY_ENABLED 也自动走多路 LLM 扩展
    KB_MULTI_QUERY_AUTO_ENUM: bool = True
    # 多要点问法下额外放大的初筛 LIMIT 与 Rerank 池（在原有 vec_k / pool_max 上叠加）
    KB_ENUM_VEC_K_BONUS: int = 20
    KB_ENUM_RERANK_POOL_BONUS: int = 36
    # Self-Query：LLM 输出 search_query + fiscal_year + sections[]，替代纯规则推断（增加一次 LLM 调用）
    KB_SELF_QUERY_ENABLED: bool = False
    KB_SELF_QUERY_MODEL: str = "deepseek-chat"
    # 带元数据过滤时，若子块合并数或父块展开数低于该阈值，再跑一轮无任何 fiscal/section 过滤的检索
    KB_METADATA_FALLBACK_MIN: int = 3
    # 财务 KPI/主要会计数据类问法：hybrid 中向量权重上限（强化关键词命中表头与关键句）
    KB_KPI_QUERY_MAX_VECTOR_WEIGHT: float = 0.44
    # 前沿产品+痛点类问法：对无具体产品名的 cover_toc 子块相似度乘数（压低封面泛段）
    KB_PRODUCT_COVER_TOC_SIM_FACTOR: float = 0.86
    # 「三大战略/四大创新」类问法：无展望关键词的 cover_toc 子块相似度乘数（压低零碳经营导向等误命中）
    KB_STRATEGY_COVER_TOC_PENALTY: float = 0.78
    # 关键词 OR clause 上限（防 SQL 过长）
    KB_KEYWORD_OR_MAX: int = 14
    # 对话/Agent 检索条数（与 eval/golden 常见 top_k 对齐；过小易只给到封面+附注而丢正文）
    KB_CHAT_TOP_K: int = 10
    # 对话传入 knowledge_base_name=default 时改为全库检索，避免文档在命名库而 default 内仅有错误/附注段导致答非所问
    KB_CHAT_SEARCH_ALL_IF_DEFAULT: bool = True
    # 问句未写报告年度、但明显在问财报表格/毛利率/分业务指标时，按该知识库 chunk 的 MAX(fiscal_year) 过滤，避免多年报混排导致答错年
    KB_USE_MAX_FISCAL_YEAR_WHEN_QUERY_UNDATED: bool = True

    # ---------- 对话工作记忆 / 长期记忆（Session LTM）----------
    # 工作记忆：按 token 滑动窗口（tiktoken cl100k_base 估算），不含 <History> 注入与本轮用户句的预留见 chat_memory 模块
    CHAT_WORKING_MEMORY_MAX_TOKENS: int = 4000
    # 从 DB 拉取的最大消息条数，再在其中做 token 截断（防超长会话一次读全表）
    CHAT_HISTORY_FETCH_LIMIT: int = 200
    # 长期记忆：当前问句向量检索注入条数
    CHAT_LTM_TOP_K: int = 3
    # 注入 <History> 的 token 预算上限（超出则截断摘要拼接）
    CHAT_LTM_INJECT_MAX_TOKENS: int = 1200
    # 被挤出窗口、且未沉淀的消息总字符低于此值则跳过摘要（省模型费用）
    CHAT_LTM_MIN_CHARS_TO_FOLD: int = 120

    # ---------- 性能打点（后端终端输出）----------
    # 默认开启：便于在本地/测试环境直接看到各模块耗时；可用环境变量 FINSIGHT_PERF=0/false 关闭
    PERF_LOGGING: bool = True

    model_config = SettingsConfigDict(env_file=".env")

settings = Settings()