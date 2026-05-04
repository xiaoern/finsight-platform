```yaml
name: eastmoney_resolve_a_share_code
description: >
  解析/识别用户文本中的 A 股标的（如“茅台”“贵州茅台”“600519”）并返回 6 位代码（code_6）。
  适用于后续需要拉取东财行情、K线、公司快照时的前置步骤。
args:
  - name: text
    type: string
    required: true
    description: 用户输入文本（可包含简称、全称、代码、行业描述等）。
```

