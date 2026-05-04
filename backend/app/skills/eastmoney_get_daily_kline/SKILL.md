```yaml
name: eastmoney_get_daily_kline
description: >
  获取 A 股日线 K 线（东财）。适用于用户问“最近走势/技术面/支撑压力/波动/趋势”或研报量化段落需要价格序列时调用。
args:
  - name: code_6
    type: string
    required: true
    description: A股 6 位代码（如 600519）。
  - name: days
    type: int
    required: false
    default: 60
    description: 获取最近 N 个交易日（默认 60）。
```

