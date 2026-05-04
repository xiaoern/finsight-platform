# FinSight Platform（给 Gemini 的项目全貌说明）

> 目标：让 Gemini 在不翻仓库的情况下，快速理解本项目**做什么**、**怎么做**、**关键模块在哪里**、以及**财报 RAG 检索链路**的核心设计与近期性能重构点。

## 项目定位（What）

FinSight Platform 是一个面向金融/上市公司场景的对话式分析系统，包含 4 类主要能力：

- **chat**：普通闲聊/泛知识问答
- **knowledge_base**：基于用户上传文档（尤其年报/财报 PDF）的 RAG 问答
- **news_summary**：基于外部工具的新闻摘要/解读（不依赖用户上传文档）
- **full_research**：多角色协作的完整研报生成流程（数据获取→量化→风控→编辑）

后端采用 **FastAPI（异步）+ SQLAlchemy AsyncSession + PostgreSQL(pgvector)**；对话编排采用 **LangGraph**；LLM 主要用 deepseek 系列（OpenAI-compatible 接口）；知识库检索为**向量 + 关键词的 Hybrid Search**，并支持 Cohere / Cross-Encoder / Flashrank 精排（可配置与自动降级）。

---

## 代码结构速览（Where）

### 后端入口与路由

- `backend/app/main.py`
  - FastAPI 应用入口、CORS、路由注册
  - 启动阶段 `lifespan()`：初始化 LangGraph + **预热 Cross-Encoder（可选）**
- `backend/app/api/chat.py`
  - `/api/chat`：SSE 流式聊天接口
  - 负责：落库用户消息、拼装上下文、调用 LangGraph、把节点事件与最终回复推给前端
- `backend/app/api/knowledge.py`
  - `/api/knowledge/upload`：上传文档入库
  - `/api/knowledge/documents`：文档列表
  - `/api/knowledge/knowledge-bases`：知识库名称列表
  - `/api/knowledge/search`：检索测试（当前实现为 query params 传参）
- `backend/app/api/sessions.py`
  - 会话列表、消息列表、删除会话等

### LangGraph 工作流（智能体编排）

- `backend/app/agents/graph.py`
  - 编译 LangGraph：入口为 `intent_classifier`，再路由到 chat/knowledge/news/research 等节点
- `backend/app/agents/nodes.py`
  - 各节点实现：
    - `intent_classifier_node`：意图分类与路由（并含财报强规则兜底）
    - `knowledge_agent_node`：知识库问答（调用 KB 检索服务）
    - `data_scout_node` / `quant_analyst_node` / `risk_manager_node` / `editor_node` / `news_summarizer_node` 等
- `backend/app/agents/state.py`
  - LangGraph 状态结构 `AgentState`（messages / next_node / intent / kb 参数 / raw_data / quant_results 等）

### 文件发现式技能（SKILL.md）

为避免在节点里硬编码工具/数据源，本项目支持“丢文件夹即可扩展”的技能系统：

- `backend/app/skills/<skill_name>/SKILL.md`
  - 以 YAML 描述工具 `name / description / args`
- `backend/app/skills/<skill_name>/handler.py`
  - 必须导出 `async def execute(**kwargs)`，返回可展示的 Markdown 或结构化文本
- `backend/app/core/skill_loader.py`
  - 扫描 `skills/`，解析 `SKILL.md`，动态加载 `handler.py`，并封装为 LangChain `StructuredTool`
- `backend/app/core/registry.py`
  - 节点侧统一通过 `langchain_tools()` 获取可绑定工具，并用 `execute_tool_by_name()` 执行

### 知识库（RAG）与数据库

- `backend/app/services/knowledge.py`
  - 文档处理（PDF/TXT）→ 分块 → embedding 入库
  - IntentPlan（一次 LLM）→ 子块 Hybrid → 子块先 Rerank → 父块展开 → Fallback 等核心逻辑
- `backend/app/models/knowledge.py`
  - ORM：`KnowledgeDocument`、`KnowledgeChunk`（包含 pgvector embedding、fiscal_year、section、parent_chunk_id）
- `backend/app/core/database.py`
  - Async SQLAlchemy engine/session 工厂、FastAPI `get_db` 依赖
- `backend/app/core/config.py`
  - 环境变量与全部可调参数（见下方“配置清单”）

### 前端（Next.js）

- `frontend/app/page.tsx`
  - 主聊天页：选择知识库、开关是否启用知识库检索、消费 SSE 流并展示节点进度
- `frontend/app/knowledge/page.tsx`
  - 知识库管理页：选择库、上传/删除文档、查看文档列表
- `frontend/app/contexts/SessionContext.tsx`
  - 会话列表/新建/删除

---

## 端到端数据流（How）

### 1）聊天与事件流（SSE）

前端 `frontend/app/page.tsx` 调用：

- `GET http://localhost:8000/api/chat?message=...&session_id=...&knowledge_base_name=...&use_knowledge_retrieval=...`

后端 `backend/app/api/chat.py`：

1. 发送首包 `meta`（是否开启 KB、请求库名、实际检索范围提示）
2. 落库用户消息（`ChatMessage`）
3. 构建上下文（短期窗口 + LTM 注入）
4. 调用 `app_graph.astream_events(...)`
5. 监听 `on_chain_start/on_chain_end`：
   - 推送节点切换事件（前端实时展示“当前阶段”）
   - 捕获 `knowledge_agent` / `chat_agent` / `editor` / `news_summarizer` 等节点输出并推送给前端

### 2）LangGraph 路由

`intent_classifier` 负责把请求分到以下分支：

- **knowledge_agent**：财报/年报/上传文档类问题 → 知识库检索回答
- **data_scout → supervisor → ...**：新闻摘要或完整研报流程
- **chat_agent**：普通聊天

此外有“强规则兜底”：包含 `年报/财报/MD&A/致股东` 等强信号时会强制走 `knowledge_agent`，避免误判漏检索。

### 3）知识库上传（文档入库）

`POST /api/knowledge/upload` → `KnowledgeService.process_document(...)`：

- 解析 PDF（PyMuPDF/fitz）或读取 TXT
- 推断 `fiscal_year`
- 对财报 PDF：按常见标题切分 section（如 `md_a/notes/income_statement/...`）
- 采用**父子块（Parent/Child Chunks）**写入 `knowledge_chunks`：
  - 父块：完整段落/章节块，`embedding = NULL`
  - 子块：父块再切小段，存向量，`parent_chunk_id → 父块 id`
  - 仅对子块批量向量化（`aembed_documents`）

### 4）知识库检索（RAG）

检索入口：`KnowledgeService.search_similar_chunks(query, db, top_k, knowledge_base_name)`

当前核心链路（已做性能重构）：

1. **IntentPlan（一次 LLM）**：同时输出元数据过滤 + 优化查询（最多 2 条）
   - 输出形态：`metadata_filters{fiscal_year, section}` + `optimized_queries[]`
2. 对每条 `optimized_queries` 走 **子块级 Hybrid 检索**：
   - 向量（pgvector `<=>`）
   - 关键词通道（ILIKE + 候选池内 BM25；缺依赖时自动降级 lexical）
   - 融合评分（可配置权重）
3. 多路结果在 Rerank 前 **按 chunk_id 去重，取 max 分**
4. **对子块进行 Rerank（Cohere / Cross-Encoder / Flashrank，或关闭）**
5. 取 Top 子块（winners），再映射并拼接对应 **父块全文** 作为最终证据片段返回给 agent
6. **Fallback（分级退化）**：结果太少时，优先放宽 section/召回强度，但**尽量保留 fiscal_year**避免跨年度污染（只有在 fiscal_year 未知时才允许退回全库无过滤）。

---

## 财报 RAG 的关键设计点（Why it works）

### 父子块策略（Parent/Child）

- **检索只在子块上做**（子块短、embedding 精准、向量索引有效）
- **回答用父块全文**（父块长，语义完整，更利于 LLM 组织答案）

### Hybrid Search（向量 + 关键词）

- 向量负责语义召回
- 关键词负责财报术语/表头/专有名词的精确命中
- 支持 `rank-bm25`（候选池内 Okapi BM25）或 lexical fallback

### Rerank 顺序的关键修复（子块先 Rerank）

将 Cross-Encoder 的输入控制在子块层，避免把“展开后的父块长文本”送入 Cross-Encoder 导致：

- 推理慢（pair 数 × 长度）
- max length 截断（精排失真）

---

## 配置清单（Environment / Settings）

配置入口：`backend/app/core/config.py`（读取 `.env`）

### 必填

- `DATABASE_URL`：PostgreSQL（需 pgvector）
- `REDIS_URL`：会话/长期记忆相关（如启用）
- `DEEPSEEK_API_KEY`
- `DEEPSEEK_BASE_URL`（默认 `https://api.zhizengzeng.com/v1`）

### 知识库检索（常用）

- `KB_CHAT_TOP_K`：对话检索返回条数
- `KB_CHAT_SEARCH_ALL_IF_DEFAULT`：默认库名时是否全库检索
- `KB_DISABLE_SECTION_FILTER`：是否禁用 section SQL 过滤
- `KB_USE_MAX_FISCAL_YEAR_WHEN_QUERY_UNDATED`：未写年份但像财务表问法时是否锚定知识库内最新年度
- `KB_CHILD_CHUNK_SIZE` / `KB_CHILD_CHUNK_OVERLAP`：父→子块再切参数（子块用于向量检索）
- `KB_KEYWORD_OR_MAX`：关键词 OR 子句上限（防 SQL 过长）

### Hybrid

- `KB_HYBRID_VECTOR_WEIGHT`
- `KB_HYBRID_KEYWORD_METHOD=bm25|lexical`
- `KB_INITIAL_RETRIEVAL_K`
- `KB_PARALLEL_SUBQUERY_PATHS`
- `KB_METADATA_FALLBACK_MIN`：带元数据过滤时召回过少的回退阈值
- `KB_INTENT_PLAN_ENABLED`（默认开启）/ `KB_INTENT_PLAN_MODEL`（默认 `deepseek-chat`）

### Rerank

- `KB_RERANK_BACKEND=auto|cohere|cross_encoder|flashrank|none`
- Cross-Encoder：
  - `KB_RERANK_CROSS_ENCODER_MODEL`（默认 `BAAI/bge-reranker-v2-m3`）
  - `KB_RERANK_CROSS_ENCODER_MAX_LENGTH`
  - `KB_RERANK_CROSS_ENCODER_BATCH`
  - `KB_RERANK_CROSS_ENCODER_MAX_PASSAGE_CHARS`
- Cohere（可选）：
  - `COHERE_API_KEY`
  - `COHERE_RERANK_MODEL`
  - `COHERE_RERANK_TIMEOUT`
- Flashrank：
  - `KB_RERANK_FLASHRANK_MIN_SPREAD`

### 多查询与意图规划（历史/可选项）

- 旧 Multi-Query / Self-Query（会增加 LLM 调用）：
  - `KB_MULTI_QUERY_ENABLED`
  - `KB_SELF_QUERY_ENABLED`

---

## 运行方式（本地开发）

### 后端

在 `backend/` 目录：

```bash
python -m app.main
```

启动阶段会：
- 编译 LangGraph
- （可选）预热 Cross-Encoder，把首次下载/加载移出首个用户请求路径

### 前端

在 `frontend/`（Next.js）启动开发服务器（项目内未展示 package.json 细节，以实际为准）。

---

## Mermaid：聊天到知识库检索时序（便于 Gemini 一眼看懂）

```mermaid
sequenceDiagram
  participant UI as Frontend (Next.js)
  participant API as FastAPI (/api/chat)
  participant LG as LangGraph
  participant KB as KnowledgeService
  participant PG as Postgres+pgvector
  participant LLM as LLM (deepseek / OpenAI-compatible)
  participant RR as Rerank (cohere/cross-encoder/flashrank)

  UI->>API: GET /api/chat?message=...&kb=...&use_kb=...
  API-->>UI: SSE meta (kb开关/库名/检索范围提示)
  API->>LG: astream_events(initial_input)
  LG->>LLM: intent_classifier (分类)
  LLM-->>LG: intent=knowledge_base
  LG-->>API: on_chain_start(knowledge_agent)
  API-->>UI: SSE node=knowledge_agent
  LG->>KB: query_knowledge_base(query, kb_name, top_k)
  KB->>LLM: IntentPlan (一次LLM产出 filters + optimized_queries<=2)
  KB->>PG: 子块 Hybrid 检索（向量 + 关键词；可多路并行）
  KB->>KB: chunk_id 去重合并（max分）
  KB->>RR: 子块 Rerank（可配置/自动降级）
  KB->>PG: winners 映射父块全文（parent_chunk_id）
  KB-->>LG: 返回父块证据 Top-K
  LG->>LLM: 组织最终回答（带引用/约束）
  LLM-->>LG: answer
  LG-->>API: on_chain_end(knowledge_agent)
  API-->>UI: SSE token（一次性文本）
```

---

## 给 Gemini 的“快速任务切入点”

如果 Gemini 需要改动/排查某个方向，可从这里入手：

- **聊天与流式事件**：`backend/app/api/chat.py`
- **意图与路由**：`backend/app/agents/nodes.py` + `backend/app/agents/graph.py`
- **知识库检索性能/准确性**：`backend/app/services/knowledge.py`
- **DB schema（pgvector / 父子块）**：`backend/app/models/knowledge.py`
- **所有可调参数**：`backend/app/core/config.py`

