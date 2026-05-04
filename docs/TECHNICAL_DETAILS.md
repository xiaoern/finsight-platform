# FinSight Platform 技术说明（架构、模型与流程）

本文档面向需要深入理解本仓库的开发者，概括 **前后端技术栈**、**各阶段使用的模型**、**LangGraph 编排**、**RAG / 记忆 / 技能** 等实现细节。配置项以 `backend/app/core/config.py` 及环境变量为准；默认值以仓库当前代码为准。

---

## 1. 项目总览

**FinSight** 是一套面向金融场景的对话与分析平台：用户通过 Web 聊天提问，后端基于 **FastAPI** 暴露 HTTP API，核心推理由 **LangGraph** 多节点工作流驱动，可路由到 **知识库 RAG**、**外部数据技能**、**完整研报流水线**（数据获取 → 量化 → 风控推理 → 撰稿 → 可选文档导出）等路径。

| 层级 | 技术 |
|------|------|
| 前端 | **Next.js 16**（App Router）、**React 19**、**Tailwind CSS v4**、**lucide-react**、**react-markdown**、**recharts**（量化图）、**SSE** 消费流式接口 |
| 后端 | **Python 3**、**FastAPI**、**Uvicorn**、**SQLAlchemy 2.x（异步）**、**PostgreSQL**、**pgvector**、**LangChain / LangGraph** |
| LLM 接入 | **OpenAI 兼容 HTTP API**（`langchain_openai.ChatOpenAI`），默认对接 **DeepSeek**，可切换 **MiniMax** |
| 向量与重排 | **OpenAI 兼容 Embeddings**；重排支持 **Cohere** / **Cross-Encoder（sentence-transformers）** / **Flashrank** 等（由配置 `KB_RERANK_BACKEND` 决定） |
| 代码执行 | **Docker** 容器（`python:3.10-slim`，网络关闭、CPU/内存限额）用于量化节点中的沙箱执行（兜底路径） |

---

## 2. 大语言模型与嵌入（按配置）

### 2.1 提供商与模型名

由环境变量 **`LLM_PROVIDER`** 控制（`deepseek` | `minimax`，默认 `deepseek`）。

| 用途 | DeepSeek（默认） | MiniMax（可选） |
|------|------------------|-----------------|
| 对话 / 工具 / 多数「快思考」任务 | `DEEPSEEK_MODEL_CHAT`（默认 `deepseek-chat`） | `MINIMAX_MODEL_CHAT`（默认 `MiniMax-M2.7`） |
| 意图分类、Supervisor 路由、风险审计（推理链） | `DEEPSEEK_MODEL_REASONER`（默认 `deepseek-reasoner`） | `MINIMAX_MODEL_REASONER`（默认 `MiniMax-M2.7`） |

- **Base URL / API Key**：DeepSeek 使用 `DEEPSEEK_BASE_URL`、`DEEPSEEK_API_KEY`；MiniMax 使用 `MINIMAX_BASE_URL`、`MINIMAX_API_KEY`。
- 代码位置：节点内统一通过 `nodes.py` 的 `_llm_cfg()` 读取配置；模块级 `reasoning_llm` 绑定 **reasoner** 模型；各节点按需 `ChatOpenAI(model=_cfg["model_chat"])` 等。

### 2.2 各后端模块使用的模型（摘要）

| 模块 | 模型类型 | 说明 |
|------|-----------|------|
| `intent_classifier_node` | Reasoner | 意图分类（与规则、关键词兜底组合） |
| `supervisor_node` | Reasoner | 研报流水线下一步路由（与 `research_pipeline` 状态布尔一起写入 prompt） |
| `chat_agent_node` | Chat | 通用闲聊 / 澄清 |
| `knowledge_agent_node` | Chat | 基于 RAG 片段生成回答（含 `<thinking>` / `<answer>` 流程，经 `cot_answer` 抽取展示） |
| `data_scout_node` | Chat + Tools | `bind_tools` 调用技能；A 股场景可直连东财类 skill |
| `tool_assistant_node` | Chat + Tools | 负面新闻等稳定路径直连 skill；其余由模型选工具 |
| `quant_analyst_node` | Chat（兜底） | **主路径**：服务端根据 `ohlcv_records` 直接算 MA10；**兜底**：模型生成 Python → Docker 沙箱执行 |
| `risk_manager_node` | Reasoner | 读取 `additional_kwargs['reasoning_content']` 等作为 R1 式思维链 |
| `editor_node` | Chat（流式） | 撰写研报正文 |
| `news_summarizer_node` | 依实现 | 新闻摘要节点（与 `raw_data` 衔接） |
| `doc_architect_node` | 依技能 | 文档导出（调用 `doc_architect` 等技能） |
| `chat_memory._summary_llm` | Chat | 长期记忆折叠：将挤出窗口的消息摘要写入 `session_memory_chunks` |
| `chat_memory.search_ltm_snippets` | Embeddings | 当前问句向量检索历史摘要 |
| RAG 可选能力 | Chat | `KB_MULTI_QUERY_*`、`KB_SELF_QUERY_*` 开启时，用 chat 模型做查询扩展或 Self-Query（见 `config.py`） |

### 2.3 嵌入（Embeddings）

- 由 **`EMBEDDINGS_PROVIDER`** 选择 `deepseek` 或 `minimax`，与 **`DEEPSEEK_EMBEDDING_MODEL`** / **`MINIMAX_EMBEDDING_MODEL`** 配合。
- 用于：知识库 chunk 入库与检索、会话长期记忆块的向量检索（维度与 `SessionMemoryChunk.embedding` 的 pgvector 定义一致，常见为 **1536**）。

---

## 3. 后端架构与目录职责

```
backend/app/
├── main.py              # FastAPI 入口、CORS、/api 路由、静态文件、lifespan 里 init_graph / 技能与 Agent 预热
├── core/
│   ├── config.py        # Pydantic Settings，全部可调参数
│   ├── database.py      # 异步 Engine / Session
│   ├── skill_loader.py  # 扫描 skills/*/SKILL.md + handler.py → StructuredTool
│   ├── agent_loader.py  # 扫描 agents/roles/*/AGENT.md → system prompt + 允许技能列表
│   ├── registry.py      # execute_tool_by_name → skill_store
│   ├── sandbox.py       # Docker 代码执行
│   └── cot_answer.py    # 从模型输出中抽取 <answer>
├── agents/
│   ├── graph.py         # LangGraph 编译：节点与边
│   ├── state.py         # AgentState TypedDict
│   ├── nodes.py         # 各节点实现（体量最大）
│   └── research_pipeline.py  # 研报阶段是否完成的判定（供 Supervisor）
├── api/
│   ├── chat.py          # SSE 流式聊天
│   ├── sessions.py      # 会话与消息 CRUD
│   ├── knowledge.py     # 知识库上传、文档列表等
│   └── tool.py          # 同步 HTTP 网关 ask_finsight（非流式整图调用）
├── services/
│   ├── knowledge.py     # 文档解析、分块、入库、query_knowledge_base 全链路
│   └── chat_memory.py   # 工作记忆窗口 + LTM 检索与折叠
├── skills/              # 每个子目录一个可发现技能（SKILL.md + handler.py）
└── models/              # SQLAlchemy ORM（chat、knowledge 等）
```

---

## 4. LangGraph 工作流（流程图）

- **不使用** LangGraph 自带的 checkpointer 做多轮持久化；多轮上下文由 **`build_chat_context_messages`** 从 DB 组装后作为 `initial_input["messages"]` 传入。
- 路由字段：各节点返回的 **`next_node`** 字符串，与 `graph.py` 中 `add_conditional_edges` 的映射表一致。

```mermaid
flowchart TD
  START([入口]) --> IC[intent_classifier]
  IC -->|chat_agent| CA[chat_agent] --> END1([END])
  IC -->|knowledge_agent| KB[knowledge_agent] --> END2([END])
  IC -->|tool_assistant| TA[tool_assistant] --> END3([END])
  IC -->|data_scout| DS[data_scout]
  IC -->|supervisor| SUP[supervisor]
  DS -->|supervisor| SUP
  DS -->|news_summarizer| NS[news_summarizer] --> END4([END])
  DS -->|end| END5([END])
  SUP -->|data_scout| DS
  SUP -->|quant_analyst| QA[quant_analyst] --> SUP
  SUP -->|risk_manager| RM[risk_manager] --> SUP
  SUP -->|editor| ED[editor] --> DA[doc_architect] --> END6([END])
  SUP -->|end| END7([END])
```

要点：

- **意图分类器** 可能根据规则强制走知识库、或识别「完整研报 / 数据调研 / 工具助手 / 闲聊」等。
- **完整研报**：`supervisor` ↔ `data_scout` / `quant_analyst` / `risk_manager` / `editor` 循环推进；`editor` 后固定经 **`doc_architect`**（导出或直通 END 由节点内逻辑决定）。
- **`data_scout`** 完成后可回 `supervisor`、去 **`news_summarizer`**、或直接 **`end`**（例如仅数据调研、等待用户下一轮）。

---

## 5. Agent 状态（`AgentState`）

主要字段（见 `agents/state.py`）：

| 字段 | 作用 |
|------|------|
| `messages` | LangChain `BaseMessage` 序列，带 `add_messages` reducer |
| `next_node` | 下游条件边使用的路由令牌 |
| `intent_type` | 意图字符串（如 `full_research`、`knowledge_base`、`chat` 等） |
| `knowledge_base_name` | 当前请求绑定的知识库名 |
| `use_knowledge_retrieval` | 是否启用知识库检索 |
| `force_knowledge_agent` | 外部网关等场景强制走知识库节点 |
| `raw_data` | 数据侦察 / 工具输出等结构化或文本负载 |
| `quant_results` | 量化结果（列表或含 error 的 dict） |
| `reasoning_chain` | Risk Manager 思维链文本 |
| `risk_audit_completed` | 显式标记风险节点已完成（供 Supervisor，避免误用关键词判断） |
| `context_files` | 上下文文件路径列表 |
| 导出相关 | `export_requested`、`export_file_format` 等（`NotRequired`） |

---

## 6. 技能系统（Skills）

- **约定**：`backend/app/skills/<skill_name>/SKILL.md`（YAML 描述 name、description、args）+ `handler.py`（导出 **`async def execute(**kwargs)`**）。
- **加载**：启动时 `skill_store.reload()`；`agent_loader` 将 AGENT.md 中的允许技能列表与 skill 名称绑定。
- **执行**：节点内通过 **`tool_registry.execute_tool_by_name(name, args)`** 调用，或对 LLM **`bind_tools`** 由模型发起 tool_calls。
- **当前技能目录示例**（以仓库为准）：`get_financial_news`、`get_market_data`、`eastmoney_*`、`macro_radar_snapshot`、`tech_ip_moat_analysis`、`get_stock_fundamentals`、`doc_architect` 等。

---

## 7. 知识库 RAG（`services/knowledge.py`）

整体设计偏向 **金融财报长文档**：父子块、章节与财年元数据、混合检索 + 重排。

典型流水线（概念顺序）：

1. **入库**：PDF/TXT → 解析分块 → 子块 embedding → 写入 PostgreSQL + **pgvector**；可含 `fiscal_year`、`section`、`parent_chunk_id` 等元数据。
2. **查询规划（可选）**：`KB_SELF_QUERY_ENABLED` 等打开时，可经 LLM 生成检索 query / 过滤条件。
3. **多子查询 / 多路检索**：枚举类问题可自动多路扩展（`KB_MULTI_QUERY_AUTO_ENUM` 等）；多路可 **并行**（`KB_PARALLEL_SUBQUERY_PATHS`）。
4. **Hybrid**：向量分数与关键词通道（BM25 或 lexical）融合，权重见 `KB_HYBRID_VECTOR_WEIGHT`、`KB_HYBRID_KEYWORD_METHOD`。
5. **初筛与池化**：`KB_INITIAL_RETRIEVAL_K`、`KB_RERANK_POOL_*` 控制进入重排的候选规模。
6. **Rerank**：`KB_RERANK_BACKEND=auto` 时按是否配置 Cohere、是否安装 sentence-transformers 等选择 **Cohere** / **Cross-Encoder（如 `BAAI/bge-reranker-v2-m3`）** / **Flashrank**；含 Flashrank 分数区分度过低时的回退逻辑。
7. **父块展开**：子块检索与重排后，按父块聚合，向 LLM 提供更长上下文。
8. **对话侧**：`query_knowledge_base` 被 `knowledge_agent_node` 调用；`KB_CHAT_TOP_K`、`KB_CHAT_SEARCH_ALL_IF_DEFAULT` 等影响条数与「default 库是否扩全库」。

聊天场景下，Agent 还可把检索结果经 **`kb_context_year_preamble`** 等拼进 system prompt，并要求模型按 `<thinking>` / `<answer>` 结构输出，前端只展示解析后的 answer。

---

## 8. 会话记忆（`services/chat_memory.py`）

| 机制 | 说明 |
|------|------|
| **工作记忆** | 从 DB 拉取最近消息，按 **tiktoken cl100k_base** 估算 token，在 `CHAT_WORKING_MEMORY_MAX_TOKENS` 预算内构造本轮 `messages` |
| **长期记忆 LTM** | 被挤出窗口且满足最小字符阈值的消息区间，经 **Chat 模型** 摘要后写入 **`session_memory_chunks`**（含 embedding） |
| **注入** | 用当前用户问题做向量检索，取 top 摘要拼成 **`<History>...</History>`** 的 `SystemMessage` 注入上下文（`CHAT_LTM_TOP_K`、`CHAT_LTM_INJECT_MAX_TOKENS`） |
| **折叠调度** | 聊天流结束后 `schedule_ltm_fold` 异步折叠（见 `chat.py` finally） |

---

## 9. HTTP API 与流式协议

| 路由前缀 | 作用 |
|----------|------|
| `/api/chat` | **GET** SSE：Query 参数含 `message`、`session_id`、`knowledge_base_name`、`use_knowledge_retrieval`；首包常发 `type: meta`，随后 `node` / `token` / `thought` / `final_data` / `error` |
| `/api/sessions` | 会话与历史消息管理 |
| `/api/knowledge` | 知识库与文档 |
| `/api/tool/ask_finsight` | **POST** 同步整图 `ainvoke`，供外部系统一次性取回复 |
| `/static` | 静态导出文件（如 docx/pdf） |

SSE 行格式：`data: {json}\n\n`；前端对超长行做缓冲按行解析（见 `page.tsx`）。

---

## 10. 前端技术细节

- **框架**：Next.js **16.1**、React **19**、TypeScript。
- **聊天页**（`app/page.tsx`）：`fetch` 读取 SSE；根据事件类型更新消息、节点名、思维链、最终研报与 `quant_results`；Recharts 展示均线图。
- **知识库页**（`app/knowledge/page.tsx`）：上传、列表、库切换。
- **主题**：`ThemeContext` + `globals.css` 中 `@custom-variant dark`，`localStorage` 键 `finsight_theme`（浅色 / 深色 / 跟随系统）；`layout.tsx` 内联脚本减轻首屏闪烁。
- **跨域**：后端 CORS 允许 `localhost:3000` / `127.0.0.1:3000`。

---

## 11. 数据库与 ORM 要点

- **PostgreSQL** + **pgvector**：知识 chunk、会话 LTM 块等向量字段。
- **聊天**：`chat_sessions`、`chat_messages`（含 `thought`、`quant_data` 文本字段）、`session_memory_chunks`。
- **知识库**：文档与 chunk 表（见 `models/knowledge.py`，含 fiscal_year、section、parent_chunk_id 等）。

迁移与脚本：仓库根目录可见 `init_db.py`、`init_pgvector.py`、各类 `add_*_column.py` 等（以实际运维为准）。

---

## 12. 评估与运维脚本（后端）

- `backend/eval/` 下含 **RAGAS**、检索评估等脚本（依赖评估数据集与环境变量）。
- 启动开发：`python -m uvicorn app.main:app` 或 `python -m app.main`（见 `main.py` 末尾）。

---

## 13. 关键配置索引（环境变量 / `Settings`）

以下为高频项，完整列表以 **`config.py`** 为准：

- **LLM**：`LLM_PROVIDER`、`DEEPSEEK_*`、`MINIMAX_*`
- **嵌入**：`EMBEDDINGS_PROVIDER`、`DEEPSEEK_EMBEDDING_MODEL`、`MINIMAX_EMBEDDING_MODEL`
- **RAG**：`KB_*` 前缀（Hybrid、BM25、Rerank、父子块、多查询、Self-Query、对话 top_k、default 全库行为等）
- **记忆**：`CHAT_WORKING_MEMORY_MAX_TOKENS`、`CHAT_LTM_*` 等
- **外部数据**：`NEWSAPI_KEY`、`FINNHUB_KEY`（部分技能可选）
- **导出链接**：`PUBLIC_BASE_URL`

---

## 14. 小结：一条用户消息在后端的大致路径

1. 前端 **SSE** 调用 `/api/chat`，可选带 `session_id`。
2. `chat_memory.build_chat_context_messages` 组装 **窗口消息 + LTM 注入**。
3. `app_graph.astream_events` 从 **`intent_classifier`** 进入。
4. 根据意图进入 **知识库 / 闲聊 / 工具助手 / 数据侦察 / 研报 Supervisor** 等分支。
5. 研报分支内 **`supervisor`** 与 **`research_pipeline`** 状态共同决定下一步；**风险**完成后写 **`risk_audit_completed`**。
6. 流式过程中 `chat.py` 解析事件向前端推送；结束后落库 **assistant** 消息，并调度 **LTM 折叠**。

---

*文档版本：与仓库代码同步撰写；若接口或默认值变更，请以源码为准。*
