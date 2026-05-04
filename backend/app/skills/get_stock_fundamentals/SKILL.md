```yaml
name: get_stock_fundamentals
description: >
  获取基本面/财务摘要（估值、市值、PE/PB、财务概览等）。适用于用户问“估值贵不贵/基本面怎样/财务健康”。
args:
  - name: ticker
    type: string
    required: true
    description: 标的（股票代码/简称）。
```

