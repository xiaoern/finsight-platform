# FinSight Platform - RAG_IMPLEMENTATION_GUIDE（最新版）

本文档以当前代码实现为准，描述 FinSight 的**知识库（RAG）上传、入库、检索、重排、以及在 LangGraph 中的调用方式**。

> 主要代码位置
> - 后端知识库领域服务：`backend/app/services/knowledge.py`
> - ORM：`backend/app/models/knowledge.py`
> - API：`backend/app/api/knowledge.py`
> - SSE 聊天入口：`backend/app/api/chat.py`
> - LangGraph 节点：`backend/app/agents/nodes.py`
> - 配置：`backend/app/core/config.py`

---

## 功能概览

本项目的知识库能力面向**年报/财报 PDF**与一般文本（TXT）：

- **上传入库**：解析文本 → 结构/递归分块 → 父子块写库 → 子块向量化（embedding）→ pgvector 存储
- **检索（Hybrid）**：子块向量召回 + 子块关键词召回 → 融合打分 → 多路结果去重合并
- **重排（Rerank）**：对子块候选进行精排（Cohere / 本地 Cross-Encoder / Flashrank，可配置与自动降级）
- **父块展开**：将命中的子块映射到父块全文，作为最终证据片段供 LLM 组织答案
- **Fallback**：元数据过滤导致召回不足时分级退化，优先“保留年度、放宽章节”，避免跨年度污染

---

## 技术栈与关键依赖

- **后端框架**：FastAPI（异步）+ SQLAlchemy AsyncSession
- **向量存储**：PostgreSQL + pgvector（`knowledge_chunks.embedding`）
- **文档解析**：PyMuPDF / `fitz`（PDF），原生文件读取（TXT）
- **文本分块**：`RecursiveCharacterTextSplitter`
- **Embedding**：`langchain_openai.OpenAIEmbeddings`（`text-embedding-3-small`，1536 维），通过 `DEEPSEEK_API_KEY` 与 `DEEPSEEK_BASE_URL` 调用 OpenAI-compatible 接口
- **关键词通道**：
  - `rank-bm25`（候选池内 Okapi BM25，推荐）
  - lexical fallback（命中率+词频启发式，BM25 不可用时自动降级）
- **Rerank（可选）**：
  - Cohere Rerank API（若配置 `COHERE_API_KEY`）
  - 本地 Cross-Encoder（`sentence-transformers`，默认 `BAAI/bge-reranker-v2-m3`）
  - Flashrank（轻量 TinyBERT；中文长财报上可能区分度不足，会自动回退 Hybrid 序）

---

## 数据模型（表结构与字段含义）

对应 ORM 定义见 `backend/app/models/knowledge.py`。

### `knowledge_documents`（文档元数据）

- **`id`**：主键
- **`filename`**：原始文件名
- **`file_type`**：`pdf` / `txt`
- **`file_size`**：字节
- **`upload_time`**：上传时间
- **`total_chunks`**：逻辑父块数量（用于列表展示；不是子块数量）
- **`knowledge_base_name`**：知识库名称（默认 `default`，支持多库隔离）
- **`fiscal_year`**：财报年度（从文件名/正文推断，可为空）
- **`description`**：可选描述（当前可空）

### `knowledge_chunks`（分块与向量）

本项目采用**父子块（Parent/Child）**模型：

- **父块**：`content` 为完整段落/表段全文，`embedding = NULL`
- **子块**：更短片段用于检索，`embedding` 存 1536 维向量，`parent_chunk_id` 指向父块

核心字段：

- **`id`**：主键
- **`document_id`**：所属文档
- **`chunk_index`**：分块序号（父/子共享一个递增序列，便于排序）
- **`content`**：文本内容（父块=全文，子块=短片段）
- **`embedding`**：`vector(1536)`（仅子块有值）
- **`fiscal_year`**：便于 SQL 过滤（与文档一致，可空）
- **`section`**：财报结构章节键（如 `md_a` / `notes` / `income_statement` 等，可空）
- **`chunk_metadata`**：JSON 字符串（heading/keywords/parent_child_strategy 等）
- **`parent_chunk_id`**：父子块关联（子→父；父为 NULL）
- **`created_at`**：创建时间

---

## 数据库准备（pgvector + 表）

当前仓库未内置 Alembic 迁移脚本与 `create_all()` 初始化逻辑；首次部署时需要你自行确保：

1. **PostgreSQL 已安装 pgvector 扩展**
2. **表已创建**（字段与 ORM 一致）

最小必需 SQL（示意，建议用你们现有 DB 管理方式落地）：

```sql
CREATE EXTENSION IF NOT EXISTS vector;

-- knowledge_documents
CREATE TABLE IF NOT EXISTS knowledge_documents (
  id SERIAL PRIMARY KEY,
  filename VARCHAR(255) NOT NULL,
  file_type VARCHAR(50) NOT NULL,
  file_size INTEGER,
  upload_time TIMESTAMPTZ DEFAULT now(),
  total_chunks INTEGER DEFAULT 0,
  description TEXT,
  knowledge_base_name VARCHAR(100) NOT NULL DEFAULT 'default',
  fiscal_year INTEGER
);
CREATE INDEX IF NOT EXISTS idx_kd_kbname ON knowledge_documents(knowledge_base_name);
CREATE INDEX IF NOT EXISTS idx_kd_fy ON knowledge_documents(fiscal_year);

-- knowledge_chunks（父/子共表，子块 embedding 非空）
CREATE TABLE IF NOT EXISTS knowledge_chunks (
  id SERIAL PRIMARY KEY,
  document_id INTEGER NOT NULL,
  chunk_index INTEGER NOT NULL,
  content TEXT NOT NULL,
  embedding vector(1536),
  fiscal_year INTEGER,
  section VARCHAR(64),
  chunk_metadata TEXT,
  parent_chunk_id INTEGER,
  created_at TIMESTAMPTZ DEFAULT now()
);
CREATE INDEX IF NOT EXISTS idx_kc_docid ON knowledge_chunks(document_id);
CREATE INDEX IF NOT EXISTS idx_kc_parent ON knowledge_chunks(parent_chunk_id);
CREATE INDEX IF NOT EXISTS idx_kc_fy ON knowledge_chunks(fiscal_year);
CREATE INDEX IF NOT EXISTS idx_kc_section ON knowledge_chunks(section);

-- 向量索引（示意：IVFFlat；实际参数请按数据量与 recall/latency 调优）
-- CREATE INDEX IF NOT EXISTS idx_kc_embedding_ivfflat
-- ON knowledge_chunks USING ivfflat (embedding vector_cosine_ops) WITH (lists = 100)
-- WHERE embedding IS NOT NULL;
```

---

## 上传入库链路（/api/knowledge/upload）

对应实现：`backend/app/api/knowledge.py` → `knowledge_service.process_document(...)`。

### 入库流程（核心步骤）

1. **保存临时文件**（`uploads/` 下，处理完成后清理）
2. **抽取全文**
   - PDF：`PyMuPDF` 按页抽取
   - TXT：优先 UTF-8，失败尝试 GBK
3. **推断财报年度**：从文件名与正文头部提取（可为空）
4. **分块策略**
   - 财报 PDF 且检测为年报风格：按常见标题切 `section`（如 `balance_sheet`/`notes`/`md_a`），并对表类章节用更细粒度与更高 overlap
   - 否则：通用递归分块（默认 1000/200）
5. **父子块构造**
   - 父块：完整文本（embedding 为空）
   - 子块：对父块再切小段（`KB_CHILD_CHUNK_SIZE` / `KB_CHILD_CHUNK_OVERLAP`），仅子块向量化
6. **批量向量化**：对所有子块使用 `aembed_documents` 批量请求
7. **写库**：先插父行（flush 获取 id），再插子行（带 embedding 与 `parent_chunk_id`）

---

## 检索链路（Hybrid + 子块先 Rerank + 父块展开）

检索入口：`knowledge_service.search_similar_chunks(query, db, top_k, knowledge_base_name)`。

### 1）IntentPlan（一次 LLM）

`_kb_intent_plan()` 用一次模型调用同时输出：

- **`metadata_filters`**：`fiscal_year`（仅用户明确给年份时才填）与 `section`（不确定可为 null）
- **`optimized_queries`**：最多 2 条优化检索句（短、可命中、避免同义重复）

> 目的：减少“多次 LLM”与“复杂链路”开销，同时把**元数据过滤 + 查询改写**合并成一次推理。

### 2）子块级 Hybrid 召回

对每条 `optimized_queries`（最多 2 路）执行 `_hybrid_search_child_level()`：

- **向量通道**：pgvector `<=>`，只查 `embedding IS NOT NULL` 的子块
- **关键词通道**：
  - 从问句抽关键词（去掉“请根据知识库/引用片段”等指令噪声）
  - 生成 OR 条件：`kc.content ILIKE %kw% OR kd.filename ILIKE %kw%`（关键词数受 `KB_KEYWORD_OR_MAX` 限制）
  - `KB_HYBRID_KEYWORD_METHOD=bm25` 时，在**候选池**（向量 Top-K ∪ 关键词 Top-K）上计算 Okapi BM25 并归一化；若缺依赖自动降级 lexical
- **融合打分**：`final = alpha*vector + (1-alpha)*keyword`，并对特定题型做轻量 multiplier（例如分部毛利率、致股东场景、三大战略/四大创新等）

同时支持多路并行：当有多条子查询且 `KB_PARALLEL_SUBQUERY_PATHS=true` 时，会做**批量 embedding + 独立 DB 会话并行查询**来降延迟。

### 3）多路合并去重（chunk_id 取 max 分）

将多路子块候选合并：

- **按 `chunk_id` 去重**
- **同一子块保留最高分**

### 4）关键修复：对子块做 Rerank（而不是父块）

当前实现固定为：**子块候选 → Rerank → 取 winners**。

原因：父块文本更长，Cross-Encoder/Flashrank 容易截断或极慢；对子块 rerank 能保证速度与精度的平衡。

Rerank 后端（`KB_RERANK_BACKEND`）：

- `auto`：优先 Cohere（有 key）→ Cross-Encoder（已安装 sentence-transformers 且偏好开启）→ Flashrank
- `cohere` / `cross_encoder` / `flashrank` / `none`：强制指定

### 5）父块展开（证据用全文）

对 Top 子块 winners 做 `_resolve_retrieval_hits_to_parents()`：

- 映射到父块（`parent_chunk_id`）
- 同一父块多子命中：保留最高分
- 返回父块列表供 `knowledge_agent` 拼上下文与回答

### 6）Fallback（分级退化）

当启用元数据 SQL 过滤（`fiscal_year` / `section`）后，若召回太少（阈值 `KB_METADATA_FALLBACK_MIN`）：

- **若 fiscal_year 已知**：优先“**保留 fiscal_year、放宽 section**”重跑一轮
- **若 fiscal_year 未知**：允许退回**无过滤全库**检索

> 目标：减少跨年度污染（例如 2023/2025 混答）同时保证有内容可答。

---

## LangGraph 中的调用方式（knowledge_agent）

当前知识库问答由 LangGraph 的 `knowledge_agent_node` 负责（见 `backend/app/agents/nodes.py`），而不是旧版“Data Scout 调用 rag tool”模式。

### 路由与强规则兜底

- `intent_classifier_node` 会在“致股东/年报/财报/MD&A/主要会计数据”等强信号出现时，**强制路由到 `knowledge_agent`**，避免误判为闲聊导致不检索。
- 同时 `chat_endpoint` 支持前端开关：`use_knowledge_retrieval`，关掉则不会走知识库分支。

### `default` 知识库名的特殊处理

对话链路下（`KB_CHAT_SEARCH_ALL_IF_DEFAULT=true` 默认开启）：

- 若用户传 `knowledge_base_name=default`（或空），会将检索范围扩为**全库**（`knowledge_base_name=None`）
- SSE 首包 meta 会明确告诉前端“实际检索范围提示”

---

## HTTP API（知识库）

前缀：`/api/knowledge`（见 `backend/app/main.py` 注册）。

### 上传文档

- **POST** `/api/knowledge/upload`
- **Content-Type**：`multipart/form-data`
- **表单字段**
  - `file`：PDF/TXT
  - `knowledge_base_name`：可选，默认 `default`

响应（字段以实际返回为准）包含：
- `document_id` / `filename`
- `total_chunks`（父块数）
- `parent_units`（父块数）
- `child_chunks`（子块数）

### 文档列表

- **GET** `/api/knowledge/documents?knowledge_base_name=...`

### 知识库名称列表

- **GET** `/api/knowledge/knowledge-bases`

### 删除文档

- **DELETE** `/api/knowledge/documents/{document_id}`

### 检索测试

- **POST** `/api/knowledge/search?query=...&top_k=...&knowledge_base_name=...`

---

## 聊天 SSE 接入（/api/chat）与知识库开关

- **GET** `/api/chat?message=...&session_id=...&knowledge_base_name=...&use_knowledge_retrieval=true|false`
- 返回 `text/event-stream`
  - 首包 `meta`：包含是否启用 KB、请求库名、实际检索范围提示
  - 过程包 `node`：LangGraph 节点切换事件（`intent_classifier` / `knowledge_agent` / `editor` 等）
  - 回复包 `token` / `final_data`：不同分支的结果推送

---

## 配置项速查（.env）

配置入口：`backend/app/core/config.py`。

### 必填

- **`DATABASE_URL`**：Async PG URL（需 pgvector）
- **`REDIS_URL`**：会话/长期记忆相关
- **`DEEPSEEK_API_KEY`**
- **`DEEPSEEK_BASE_URL`**：默认 `https://api.zhizengzeng.com/v1`

### 知识库检索（常用）

- **`KB_CHAT_TOP_K`**：对话知识库检索条数（`knowledge_agent` 用）
- **`KB_CHAT_SEARCH_ALL_IF_DEFAULT`**：对话传 `default` 时是否改为全库检索
- **`KB_INITIAL_RETRIEVAL_K`**：每路初筛 LIMIT
- **`KB_PARALLEL_SUBQUERY_PATHS`**：多路子查询是否并行
- **`KB_CHILD_CHUNK_SIZE`** / **`KB_CHILD_CHUNK_OVERLAP`**：父→子再切参数
- **`KB_DISABLE_SECTION_FILTER`**：禁用 section SQL 过滤
- **`KB_USE_MAX_FISCAL_YEAR_WHEN_QUERY_UNDATED`**：未写年份但像表格 KPI 问法时，锚定知识库最新年度

### Hybrid

- **`KB_HYBRID_VECTOR_WEIGHT`**：向量权重（关键词权重为 \(1-\alpha\)）
- **`KB_HYBRID_KEYWORD_METHOD=bm25|lexical`**
- **`KB_KEYWORD_OR_MAX`**：关键词 OR 子句上限

### Rerank

- **`KB_RERANK_BACKEND=auto|cohere|cross_encoder|flashrank|none`**
- Cohere：
  - **`COHERE_API_KEY`**
  - **`COHERE_RERANK_MODEL`**
- Cross-Encoder：
  - **`KB_RERANK_CROSS_ENCODER_MODEL`**
  - **`KB_RERANK_CROSS_ENCODER_MAX_LENGTH`**
  - **`KB_RERANK_CROSS_ENCODER_BATCH`**
  - **`KB_RERANK_CROSS_ENCODER_MAX_PASSAGE_CHARS`**
- Flashrank：
  - **`KB_RERANK_FLASHRANK_MIN_SPREAD`**

### 规划与退化（可选）

- **`KB_INTENT_PLAN_ENABLED`** / **`KB_INTENT_PLAN_MODEL`**
- **`KB_METADATA_FALLBACK_MIN`**
- **`KB_MULTI_QUERY_ENABLED`** / **`KB_MULTI_QUERY_AUTO_ENUM`**（当前 IntentPlan 已能输出最多 2 路 optimized_queries，通常不需要额外 Multi-Query）
- **`KB_SELF_QUERY_ENABLED`**（另一路 Self-Query 能输出 sections[]，当前默认关闭）

---

## 本地运行（开发）

### 后端

在 `backend/`：

```bash
python -m app.main
```

启动时会：
- 编译 LangGraph（`init_graph()`）
- （可选）预热 Cross-Encoder（把首次下载/加载移出首请求）

### 前端

在 `frontend/` 启动 Next.js 开发服务器（以项目实际脚本为准）。

---

## 常见排障与调优要点

### 1）“检索慢/首问很慢”

- Cross-Encoder 首次下载/加载会慢：可保持 `KB_WARMUP_CROSS_ENCODER_ON_STARTUP=true`
- 确认 Cross-Encoder 跑在 GPU（日志会打印 device）；CPU 上对大候选池很慢
- 降低 rerank 池上限：`KB_CHILD_RERANK_POOL_CAP`（如存在）/ `KB_RERANK_POOL_MAX`

### 2）“结果跨年度混用/答错年份”

- 确保文档入库时 `fiscal_year` 能被推断（文件名/正文中包含 20XX）
- 保持 `KB_USE_MAX_FISCAL_YEAR_WHEN_QUERY_UNDATED=true`（财务表类问法锚定最新年）
- 观察 fallback 日志：是否触发了“无过滤全库”，必要时调大 `KB_METADATA_FALLBACK_MIN` 或优化分块/关键词

### 3）“关键词检索弱/术语打不出来”

- 安装 `rank-bm25`（否则会自动降级 lexical）
-（可选）安装 `jieba`，BM25 分词更适合中文财报术语
- 调整 `KB_HYBRID_VECTOR_WEIGHT`，财报 KPI/表格定位题一般更依赖关键词通道

### 4）“Flashrank 重排像没重排”

- 中文长财报上 TinyBERT 可能分数几乎无区分度，系统会检测 spread 并回退 Hybrid 序
- 若你更看重精排质量，建议使用 Cross-Encoder（安装 `sentence-transformers`）或 Cohere







