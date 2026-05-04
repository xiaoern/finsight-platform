```yaml
name: get_market_data
description: >
  获取市场行情数据（价格/涨跌幅/成交量等）。适用于用户询问“股价走势/最近涨跌/价格区间/波动/技术面”。
args:
  - name: ticker
    type: string
    required: true
    description: 标的（股票代码/简称）。
  - name: period
    type: string
    required: false
    default: 1mo
    description: 周期（如 5d, 1mo, 3mo, 6mo, 1y）。
```

