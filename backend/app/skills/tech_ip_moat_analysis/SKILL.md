```yaml
name: tech_ip_moat_analysis
description: >
  科技企业护城河分析（专利维度）。当用户在分析科技股/硬科技公司时，若需要从专利与权利要求摘要角度
  判断技术壁垒（算法/控制/硬件架构/数据闭环等）与护城河深度时调用。
args:
  - name: company_name
    type: string
    required: true
    description: 公司名称（如“宁德时代”“英伟达”“华为”）。
```

本技能返回可直接展示的 Markdown（方向分布 + 护城河总结 + 关键要点）。

