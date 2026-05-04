# 智能意图识别流程测试指南

## 🎯 改进后的交互流程

### 流程图
```
用户提问
    ↓
意图分类器
    ↓
┌─────────────┬──────────────────┬─────────────┐
│             │                  │             │
普通对话      知识库问答         完整研报流程
│             │                  │
直接回答      ↓                  启动多智能体
结束          基于知识库回答
              ↓
              询问：要不要调研股市数据？
              ↓
          ┌───────┴────────┐
          │                │
         是                否
          │                │
      获取股市数据         结束
          ↓
      展示数据摘要
          ↓
      询问：要不要生成研报？
          ↓
      ┌───────┴────────┐
      │                │
     是                否
      │                │
  启动完整研报流程     结束
```

## 📝 测试场景

### 场景 1：普通对话
**用户**: "你好，你是谁？"
**预期**:
- 意图分类: `chat`
- 节点路径: `intent_classifier` → `chat_agent` → `END`
- 回复: 介绍 FinSight AI 身份

### 场景 2：知识库问答 → 拒绝调研
**用户**: "比亚迪最近的营收情况怎么样？"
**预期**:
- 意图分类: `knowledge_base`
- 节点路径: `intent_classifier` → `knowledge_agent` → `END`
- 回复: 基于知识库内容回答 + 询问"要不要调研股市数据？"

**用户**: "不用了"
**预期**:
- 意图分类: `declined`
- 节点路径: `intent_classifier` → `END`
- 回复: 结束对话

### 场景 3：知识库问答 → 同意调研 → 拒绝研报
**用户**: "茅台的财务状况如何？"
**预期**:
- 意图分类: `knowledge_base`
- 节点路径: `intent_classifier` → `knowledge_agent` → `END`
- 回复: 基于知识库内容回答 + 询问"要不要调研股市数据？"

**用户**: "好的，帮我看看"
**预期**:
- 意图分类: `data_research`
- 节点路径: `intent_classifier` → `data_scout` → `END`
- 回复: 股市数据摘要 + 询问"要不要生成完整研报？"

**用户**: "不用了"
**预期**:
- 意图分类: `declined`
- 节点路径: `intent_classifier` → `END`
- 回复: 结束对话

### 场景 4：完整流程（知识库 → 调研 → 研报）
**用户**: "比亚迪的投资价值怎么样？"
**预期**:
- 意图分类: `knowledge_base`
- 节点路径: `intent_classifier` → `knowledge_agent` → `END`
- 回复: 基于知识库内容回答 + 询问"要不要调研股市数据？"

**用户**: "要"
**预期**:
- 意图分类: `data_research`
- 节点路径: `intent_classifier` → `data_scout` → `END`
- 回复: 股市数据摘要 + 询问"要不要生成完整研报？"

**用户**: "好的"
**预期**:
- 意图分类: `full_research`
- 节点路径: `intent_classifier` → `supervisor` → `quant_analyst` → `risk_manager` → `editor` → `END`
- 回复: 完整投资研报（包含量化分析、风险评估、图表等）

### 场景 5：直接要求研报
**用户**: "帮我生成比亚迪的投资研报"
**预期**:
- 意图分类: `full_research`
- 节点路径: `intent_classifier` → `supervisor` → `data_scout` → `quant_analyst` → `risk_manager` → `editor` → `END`
- 回复: 完整投资研报（不经过询问，直接生成）

## 🔍 关键改进点

### 1. 意图分类器增强
- 新增 `knowledge_base` 意图类型
- 支持识别用户对引导问题的回复（是/否）
- 根据上下文判断用户意图

### 2. 新增知识库问答节点
- 优先使用知识库内容回答
- 回答后主动询问是否需要调研股市数据
- 保持对话的连贯性

### 3. 数据调研节点改进
- 获取数据后生成简要摘要
- 询问用户是否需要生成完整研报
- 支持两种模式：独立调研 / 完整流程

### 4. 状态管理优化
- 新增 `knowledge_base_name` 字段
- 支持多轮对话的意图追踪
- 通过 `intent_type` 区分不同流程

## 🧪 测试步骤

1. **重启后端服务**
   ```bash
   cd backend
   uvicorn app.main:app --reload
   ```

2. **打开前端页面**
   - 访问 http://localhost:3000
   - 选择知识库（如"比亚迪知识库"）

3. **按场景测试**
   - 依次输入测试场景中的用户消息
   - 观察后端日志中的节点路径
   - 验证前端显示的回复内容

4. **检查日志输出**
   ```
   --- [Intent Classifier] 正在分析用户意图 ---
   --- [Intent] 检测到财报问题，先用知识库回答 ---
   --- [Knowledge Agent] 检索到 3 条相关文档 ---
   --- [Knowledge Agent End] 开始发送回复，长度: 256 字 ---
   ```

## 📊 预期效果

### 用户体验提升
- ✅ 快速响应：简单问题直接回答，不启动重型流程
- ✅ 渐进式引导：根据用户需求逐步深入
- ✅ 灵活选择：用户可以随时决定是否继续

### 系统效率提升
- ✅ 资源优化：避免不必要的 API 调用
- ✅ 成本控制：只在需要时调用外部数据和量化分析
- ✅ 响应速度：知识库问答比完整研报快 10 倍以上

## 🐛 调试技巧

### 查看意图分类结果
```python
# 在 intent_classifier_node 中添加
print(f"[DEBUG] 用户消息: {user_query}")
print(f"[DEBUG] 分类结果: {intent}")
print(f"[DEBUG] 下一个节点: {next_node}")
```

### 查看知识库检索结果
```python
# 在 knowledge_agent_node 中添加
print(f"[DEBUG] 检索到的文档数: {len(kb_results)}")
print(f"[DEBUG] 第一条文档: {kb_results[0] if kb_results else 'None'}")
```

### 查看用户回复识别
```python
# 在 intent_classifier_node 中添加
print(f"[DEBUG] 上一条 AI 消息: {last_ai_msg[:50]}...")
print(f"[DEBUG] 用户回复: {user_query}")
print(f"[DEBUG] 是否肯定: {is_positive}, 是否否定: {is_negative}")
```

## 🎉 成功标志

当你看到以下日志输出时，说明改进成功：

```
--- [Intent] 检测到财报问题，先用知识库回答 ---
--- [Knowledge Agent] 检索到 3 条相关文档 ---
--- [Knowledge Agent End] 回复完成，长度: 256 字 ---
（用户回复"要"）
--- [Intent] 用户同意调研数据，启动数据获取 ---
--- [Worker] Data Scout 正在请求外部数据 ---
--- [Data Scout End] 数据摘要完成，长度: 128 字 ---
（用户回复"好的"）
--- [Intent] 用户同意生成研报，启动完整流程 ---
--- [Supervisor] 正在规划任务流水线 ---
```






