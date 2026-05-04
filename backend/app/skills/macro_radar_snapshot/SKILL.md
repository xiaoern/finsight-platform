```yaml
name: macro_radar_snapshot
description: >
  宏观经济雷达（水位线快照）。当用户需要快速获取并解读宏观关键指标（如 CPI、政策利率、国债收益率），
  或在风险管理/资产配置场景下需要“当前宏观水位线”时调用。
args:
  - name: region
    type: string
    required: false
    default: US
    description: 宏观区域（US 或 CN）。US 默认尝试 FRED（如未配置则用 mock），CN 走 mock/占位接口。
```

本技能返回可直接展示的 Markdown（表格 + 趋势解读）。

