# LangGraph 多轮上下文记忆功能 - 实现总结

## 🎯 实现目标

为 FinSight AI 平台添加基于 LangGraph Checkpointer 的多轮对话上下文记忆功能，支持：
- ✅ 跨轮次的对话历史保持
- ✅ 代词理解（"这家公司"、"它"等）
- ✅ 会话隔离（每个 session_id 独立）
- ✅ 持久化存储（PostgreSQL）

## 📦 已修改的文件

### 1. 后端核心文件

| 文件 | 修改内容 |
|------|---------|
| `backend/requirements.txt` | 添加 `langgraph-checkpoint-postgres` 和 `psycopg` |
| `backend/app/agents/graph.py` | 初始化 PostgresSaver，编译图时传入 checkpointer |
| `backend/app/agents/nodes.py` | 修改 `intent_classifier_node` 和 `data_scout_node` 支持上下文 |
| `backend/app/api/chat.py` | 传递 `config={"configurable": {"thread_id": session_id}}` |
| `backend/init_db.py` | 添加 Checkpointer 表初始化 |

### 2. 新增文件

| 文件 | 说明 |
|------|------|
| `LANGGRAPH_MEMORY_GUIDE.md` | 详细的使用指南和技术文档 |
| `backend/test_memory.py` | 记忆功能测试脚本 |

## 🔧 关键技术实现

### 1. Checkpointer 初始化

```python
# backend/app/agents/graph.py
from langgraph.checkpoint.postgres import PostgresSaver

sync_db_url = settings.DATABASE_URL.replace("postgresql+asyncpg://", "postgresql://")
checkpointer = PostgresSaver.from_conn_string(sync_db_url)
checkpointer.setup()

app_graph = workflow.compile(checkpointer=checkpointer)
```

### 2. API 调用配置

```python
# backend/app/api/chat.py
config = {"configurable": {"thread_id": session_id}}

async for event in app_graph.astream_events(
    {"messages": [HumanMessage(content=message)]},
    config=config,
    version="v2"
):
    # 处理事件
```

### 3. 节点上下文感知

```python
# backend/app/agents/nodes.py
async def intent_classifier_node(state: AgentState):
    messages = state["messages"]
    user_query = messages[-1].content  # 最新消息
    
    # 获取最近3轮对话历史
    recent_history = []
    for msg in messages[-6:]:
        if msg.type == "human":
            recent_history.append(f"用户: {msg.content}")
        elif msg.type == "ai":
            recent_history.append(f"助手: {msg.content[:100]}...")
    
    # 在 prompt 中使用历史上下文
    classification_prompt = f"""
    【历史对话上下文】: {context_str}
    【当前用户问题】: {user_query}
    ...
    """
```

## 🚀 部署步骤

### 1. 安装依赖

```bash
cd backend
pip install langgraph-checkpoint-postgres psycopg
```

### 2. 初始化数据库

```bash
python init_db.py
```

输出示例：
```
Database tables created successfully!
Created tables:
  - chat_sessions
  - chat_messages
  - checkpoints (LangGraph memory)
  - checkpoint_writes (LangGraph memory)

LangGraph Checkpointer initialized successfully!
```

### 3. 测试记忆功能（可选）

```bash
python test_memory.py
```

### 4. 启动服务

```bash
# 后端
python -m app.main

# 前端（新终端）
cd ../frontend
npm run dev
```

## 📊 数据库表结构

### checkpoints 表
存储每个会话的完整 state 快照

```sql
CREATE TABLE checkpoints (
    thread_id TEXT,
    checkpoint_ns TEXT,
    checkpoint_id TEXT,
    parent_checkpoint_id TEXT,
    type TEXT,
    checkpoint JSONB,  -- 完整的 state 快照
    metadata JSONB,
    PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id)
);
```

### checkpoint_writes 表
存储每次状态更新的详细记录

```sql
CREATE TABLE checkpoint_writes (
    thread_id TEXT,
    checkpoint_ns TEXT,
    checkpoint_id TEXT,
    task_id TEXT,
    idx INTEGER,
    channel TEXT,
    type TEXT,
    value JSONB,
    PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id, task_id, idx)
);
```

## 🎬 使用示例

### 场景：多轮股票分析

```
用户: 分析比亚迪最近的走势
AI: [生成详细的比亚迪分析报告，包含价格走势、技术指标等]

用户: 这家公司有没有法律纠纷？
AI: [自动识别"这家公司"指比亚迪，查询相关新闻]
    根据最新新闻，比亚迪近期面临以下法律情况...

用户: 它的营收增长如何？
AI: [自动识别"它"指比亚迪，分析财务数据]
    比亚迪的营收增长情况如下...
```

### 工作原理

1. **第1轮**：用户提到"比亚迪"
   - LangGraph 保存 checkpoint，包含用户消息和 AI 回复
   
2. **第2轮**：用户说"这家公司"
   - LangGraph 自动加载第1轮的 checkpoint
   - Intent Classifier 看到历史中提到了"比亚迪"
   - Data Scout 使用"比亚迪"作为查询参数
   
3. **第3轮**：用户说"它"
   - LangGraph 加载前2轮的 checkpoint
   - 系统识别"它"指代"比亚迪"

## 🔍 调试技巧

### 查看历史消息

在任何节点中添加：

```python
messages = state["messages"]
print(f"历史消息数量: {len(messages)}")
for i, msg in enumerate(messages):
    print(f"[{i}] {msg.type}: {msg.content[:50]}...")
```

### 查看数据库中的 Checkpoint

```sql
-- 查看某个会话的所有检查点
SELECT 
    thread_id, 
    checkpoint_id, 
    jsonb_array_length(checkpoint->'channel_values'->'messages') as message_count,
    metadata
FROM checkpoints 
WHERE thread_id = 'your-session-id'
ORDER BY checkpoint_id DESC;
```

### 清除测试数据

```sql
-- 清除特定会话的历史
DELETE FROM checkpoints WHERE thread_id = 'test_session_123';
DELETE FROM checkpoint_writes WHERE thread_id = 'test_session_123';
```

## ⚠️ 注意事项

### 1. 数据库连接字符串

PostgresSaver 需要使用 `psycopg` (同步驱动)，而不是 `asyncpg`：

```python
# ❌ 错误
checkpointer = PostgresSaver.from_conn_string(
    "postgresql+asyncpg://user:pass@host/db"
)

# ✅ 正确
sync_db_url = settings.DATABASE_URL.replace("postgresql+asyncpg://", "postgresql://")
checkpointer = PostgresSaver.from_conn_string(sync_db_url)
```

### 2. 首次运行必须调用 setup()

```python
checkpointer.setup()  # 创建 checkpoints 和 checkpoint_writes 表
```

### 3. 每次调用必须传入 config

```python
# ❌ 错误：没有传入 config，无法保存/加载历史
result = await app_graph.ainvoke({"messages": [msg]})

# ✅ 正确：传入 thread_id
config = {"configurable": {"thread_id": session_id}}
result = await app_graph.ainvoke({"messages": [msg]}, config=config)
```

## 🎯 核心优势

### 1. 原生集成
- 使用 LangGraph 官方 Checkpointer，无需自己实现记忆逻辑
- 自动处理消息合并、状态保存、历史加载

### 2. 持久化存储
- 使用 PostgreSQL，数据不会丢失
- 支持复杂查询和数据分析

### 3. 会话隔离
- 每个 session_id 对应独立的 thread_id
- 不同用户、不同会话完全隔离

### 4. 灵活扩展
- 可以轻松切换到 Redis Checkpointer（短期缓存）
- 可以添加自定义的 Checkpointer 实现

## 📈 性能优化建议

### 1. 限制历史消息数量

```python
# 只使用最近5轮对话
recent_messages = messages[-10:]
```

### 2. 定期清理旧数据

```sql
-- 删除30天前的检查点
DELETE FROM checkpoints 
WHERE (checkpoint->>'ts')::bigint < EXTRACT(EPOCH FROM NOW() - INTERVAL '30 days') * 1000;
```

### 3. 添加索引

```sql
CREATE INDEX idx_checkpoints_thread_id ON checkpoints(thread_id);
CREATE INDEX idx_checkpoint_writes_thread_id ON checkpoint_writes(thread_id);
```

## 🔮 未来扩展方向

- [ ] 对话摘要（长对话自动压缩）
- [ ] 对话分支（回退到历史点重新提问）
- [ ] 跨会话知识共享（用户级别的长期记忆）
- [ ] 对话分析和可视化
- [ ] 混合存储（Redis + PostgreSQL）

## 📚 参考资料

- [LangGraph Checkpointer 官方文档](https://langchain-ai.github.io/langgraph/reference/checkpoints/)
- [PostgreSQL Checkpointer GitHub](https://github.com/langchain-ai/langgraph/tree/main/libs/checkpoint-postgres)
- [LangGraph Memory 最佳实践](https://langchain-ai.github.io/langgraph/how-tos/persistence/)

---

**实现完成时间**: 2026-02-26  
**LangGraph 版本**: 0.0.20  
**Checkpointer 版本**: langgraph-checkpoint-postgres 1.0.2







