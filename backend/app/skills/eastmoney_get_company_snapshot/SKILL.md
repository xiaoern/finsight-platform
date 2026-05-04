```yaml
name: eastmoney_get_company_snapshot
description: >
  获取 A 股公司快照（东财：市值、估值、最新价、涨跌、关键指标）。适用于研报/基本面快照/估值讨论等。
args:
  - name: code_6
    type: string
    required: true
    description: A股 6 位代码（如 600519）。
```

