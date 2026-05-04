```yaml
name: doc_architect
description: >
  将主编/分析结果（Markdown）导出为专业文档文件（docx/pdf）。当用户提出“导出文件”“打印报告”“生成 Word 文档”“撰写正式研报”等需求时使用。
args:
  - name: markdown
    type: string
    required: true
    description: 需要导出的 Markdown 内容（来自 editor_node）。
  - name: company_name
    type: string
    required: false
    default: ""
    description: 公司名（用于文件命名；为空则尝试从内容/指令中推断）。
  - name: file_format
    type: string
    required: false
    default: docx
    description: 导出格式（docx/pdf）。
  - name: template_style
    type: string
    required: false
    default: formal
    description: 文档风格（formal/simple）。
```

