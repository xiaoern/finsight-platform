```yaml
name: get_financial_news
description: >
  获取并解读指定标的的相关新闻（默认返回结构化 Markdown 报告：总览 + Top 新闻 + 综合分析 + 关注建议）。
  适用于用户问“最近有什么新闻/利好利空/舆情变化/政策影响/业绩驱动”等问题。
args:
  - name: ticker
    type: string
    required: true
    description: 标的（支持中文简称、A股6位代码、带后缀代码等）。
  - name: query
    type: string
    required: false
    description: 可选关注点（如“业绩”“政策”“订单”“风险”“负面”）。
```

