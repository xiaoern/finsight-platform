# LangGraph 多轮上下文记忆功能实现指南

## 功能概述

已成功为 FinSight AI 平台集成 LangGraph 原生的 Checkpointer 机制，实现多轮对话上下文记忆功能。

## 核心特性

✅ **持久化记忆**：使用 PostgreSQL 作为 Checkpointer 存储，支持长期记忆
✅ **自动上下文管理**：LangGraph 自动合并历史消息和新消息
✅ **代词理解**：支持"这家公司"、"它"等代词指代之前提到的股票
✅ **会话隔离**：每个 session_id 对应独立的对话线程
✅ **智能意图识别**：意图分类器能够基于历史上下文判断用户意图

## 技术架构

### 1. Checkpointer 选型

使用 **PostgreSQL Checkpointer** (`langgraph-checkpoint-postgres`)：
- ✅ 长期持久化存储
- ✅ 与现有数据库集成
- ✅ 支持高并发访问
- ✅ 数据可查询、可备份

### 2. State 设计

```python
class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], add_messages]  # 自动合并消息
    next_node: str
    intent_type: str
    raw_data: dict
    quant_results: dict
    reasoning_chain: str
    context_files: List[str]
```

关键点：
- `messages` 字段使用 `add_messages` 注解，LangGraph 会自动合并新老消息
- 每次调用只需传入当前消息，历史消息由 Checkpointer 自动加载

### 3. Graph 编译配置

```python
from langgraph.checkpoint.postgres import PostgresSaver

# 初始化 Checkpointer
sync_db_url = settings.DATABASE_URL.replace("postgresql+asyncpg://", "postgresql://")
checkpointer = PostgresSaver.from_conn_string(sync_db_url)
checkpointer.setup()  # 创建表

# 编译图
app_graph = workflow.compile(checkpointer=checkpointer)
```

### 4. API 调用配置

```python
# 在 FastAPI 端点中
config = {"configurable": {"thread_id": session_id}}

# 调用图时传入 config
async for event in app_graph.astream_events(
    {"messages": [HumanMessage(content=message)]},
    config=config,
    version="v2"
):
    # 处理事件
```

## 部署步骤

### 1. 安装依赖

```bash
cd backend
pip install langgraph-checkpoint-postgres psycopg
```

或使用 requirements.txt：

```bash
pip install -r requirements.txt
```

### 2. 初始化数据库

```bash
python init_db.py
```

这将创建以下表：
- `chat_sessions` - 会话表
- `chat_messages` - 消息表
- `checkpoints` - LangGraph 检查点表
- `checkpoint_writes` - LangGraph 写入记录表

### 3. 启动服务

```bash
# 后端
python -m app.main

# 前端（新终端）
cd ../frontend
npm run dev
```

## 使用示例

### 场景 1: 多轮股票分析

```
用户: 分析比亚迪最近的走势
AI: [生成详细的比亚迪分析报告]

用户: 这家公司有没有法律纠纷？
AI: [自动识别"这家公司"指比亚迪，查询相关新闻]

用户: 它的营收增长如何？
AI: [自动识别"它"指比亚迪，分析财务数据]
```

### 场景 2: 跨会话隔离

```
会话 A (session_id: abc123):
用户: 分析特斯拉
AI: [特斯拉分析]

会话 B (session_id: def456):
用户: 分析英伟达
AI: [英伟达分析]

# 两个会话的上下文完全独立
```

## 核心实现细节

### 1. Intent Classifier 上下文感知

```python
async def intent_classifier_node(state: AgentState):
    # 获取最新消息
    messages = state["messages"]
    user_query = messages[-1].content
    
    # 获取最近3轮对话历史
    recent_history = []
    for msg in messages[-6:]:
        if msg.type == "human":
            recent_history.append(f"用户: {msg.content}")
        elif msg.type == "ai":
            recent_history.append(f"助手: {msg.content[:100]}...")
    
    # 在 prompt 中包含历史上下文
    classification_prompt = f"""
    【历史对话上下文】:
    {context_str}
    
    【当前用户问题】: {user_query}
    
    判断是否需要进入研报流程...
    """
```

### 2. Data Scout 代词理解

```python
async def data_scout_node(state: AgentState):
    # 提取历史对话中提到的股票
    recent_stocks = []
    for msg in messages[-6:]:
        if msg.type == "human":
            for stock in ['比亚迪', '茅台', '特斯拉', ...]:
                if stock in msg.content:
                    recent_stocks.append(stock)
    
    # 在工具调用时使用上下文
    system_prompt = f"""
    【历史上下文中提到的股票】: {context_stocks}
    
    如果用户使用代词，请使用历史上下文中最近提到的股票...
    """
```

### 3. 消息流转机制

```
用户发送消息 → FastAPI 接收
    ↓
传入 config = {"configurable": {"thread_id": session_id}}
    ↓
LangGraph 自动加载该 thread_id 的历史消息
    ↓
合并历史消息 + 新消息 → state["messages"]
    ↓
各节点处理（可访问完整历史）
    ↓
执行完成后，LangGraph 自动保存新的 checkpoint
```

## 数据库表结构

### checkpoints 表

| 字段 | 类型 | 说明 |
|------|------|------|
| thread_id | String | 会话线程 ID（对应 session_id） |
| checkpoint_ns | String | 检查点命名空间 |
| checkpoint_id | String | 检查点 ID |
| parent_checkpoint_id | String | 父检查点 ID |
| type | String | 检查点类型 |
| checkpoint | JSONB | 完整的 state 快照 |
| metadata | JSONB | 元数据 |

### checkpoint_writes 表

| 字段 | 类型 | 说明 |
|------|------|------|
| thread_id | String | 会话线程 ID |
| checkpoint_ns | String | 检查点命名空间 |
| checkpoint_id | String | 检查点 ID |
| task_id | String | 任务 ID |
| idx | Integer | 写入索引 |
| channel | String | 通道名称 |
| type | String | 写入类型 |
| value | JSONB | 写入值 |

## 调试技巧

### 1. 查看历史消息

```python
# 在节点中打印历史消息
messages = state["messages"]
print(f"历史消息数量: {len(messages)}")
for i, msg in enumerate(messages):
    print(f"[{i}] {msg.type}: {msg.content[:50]}...")
```

### 2. 查看 Checkpoint 数据

```sql
-- 查看某个会话的所有检查点
SELECT thread_id, checkpoint_id, created_at 
FROM checkpoints 
WHERE thread_id = 'your-session-id'
ORDER BY created_at DESC;

-- 查看检查点详情
SELECT checkpoint 
FROM checkpoints 
WHERE thread_id = 'your-session-id' 
ORDER BY created_at DESC 
LIMIT 1;
```

### 3. 清除会话历史

```python
# 如果需要清除某个会话的历史
from app.agents.graph import checkpointer

# 删除特定 thread 的所有检查点
# 注意：PostgresSaver 没有直接的删除方法，需要手动操作数据库
```

## 性能优化

### 1. 限制历史消息数量

```python
# 在节点中只使用最近 N 轮对话
recent_messages = messages[-10:]  # 最近5轮（每轮2条消息）
```

### 2. 定期清理旧检查点

```sql
-- 删除30天前的检查点
DELETE FROM checkpoints 
WHERE created_at < NOW() - INTERVAL '30 days';

DELETE FROM checkpoint_writes 
WHERE created_at < NOW() - INTERVAL '30 days';
```

### 3. 添加索引

```sql
-- 为常用查询添加索引
CREATE INDEX idx_checkpoints_thread_id ON checkpoints(thread_id);
CREATE INDEX idx_checkpoints_created_at ON checkpoints(created_at);
```

## 常见问题

### Q1: 为什么使用 PostgreSQL 而不是 Redis？

**A**: 
- PostgreSQL 适合长期存储，支持复杂查询
- Redis 适合短期缓存，但数据可能丢失
- 本项目已有 PostgreSQL，无需额外部署 Redis
- 如果需要更快的响应速度，可以考虑 Redis + PostgreSQL 混合方案

### Q2: 如何处理超长对话历史？

**A**: 
- 在节点中只使用最近 N 轮对话
- 使用摘要技术压缩历史信息
- 定期归档旧对话

### Q3: 多个用户会话会互相干扰吗？

**A**: 
不会。每个 session_id 对应独立的 thread_id，LangGraph 会自动隔离不同线程的数据。

### Q4: 如何迁移现有对话到新系统？

**A**: 
可以编写脚本将 `chat_messages` 表中的数据转换为 LangGraph checkpoint 格式，但通常不需要，新对话会自动使用新系统。

## 未来扩展

- [ ] 支持对话摘要（长对话自动压缩）
- [ ] 支持对话分支（用户可以回退到某个历史点重新提问）
- [ ] 支持跨会话知识共享（用户级别的长期记忆）
- [ ] 支持对话导出和导入
- [ ] 添加对话分析和可视化

## 参考资料

- [LangGraph Checkpointer 文档](https://langchain-ai.github.io/langgraph/reference/checkpoints/)
- [PostgreSQL Checkpointer](https://github.com/langchain-ai/langgraph/tree/main/libs/checkpoint-postgres)
- [LangGraph Memory 最佳实践](https://langchain-ai.github.io/langgraph/how-tos/persistence/)







