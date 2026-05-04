"""技能处理器：将研报/长文整理为结构化 Markdown 文档并落盘，供下载或后续引用。"""
from __future__ import annotations

import re
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Optional, Tuple

from app.core.config import settings


def _safe_filename_part(s: str) -> str:
    """
    允许中文/字母/数字/下划线/短横线，去掉其它字符，避免 Windows 文件名非法字符。
    """
    s = (s or "").strip()
    if not s:
        return ""
    s = re.sub(r"\s+", "_", s)
    s = re.sub(r"[^\u4e00-\u9fffA-Za-z0-9_-]+", "", s)
    return s[:48]


def _guess_company_name(company_name: str, markdown: str) -> str:
    cn = _safe_filename_part(company_name)
    if cn:
        return cn
    # 从标题行/首段里猜一个中文公司名（2-20 个汉字）
    head = (markdown or "").strip().splitlines()[:20]
    txt = "\n".join(head)
    m = re.search(r"([\u4e00-\u9fff]{2,20})", txt)
    if m:
        return _safe_filename_part(m.group(1)) or "report"
    return "report"


def _exports_dir() -> Path:
    # backend/app/skills/doc_architect/handler.py -> backend/static/exports
    backend_root = Path(__file__).resolve().parents[3]
    return backend_root / "static" / "exports"


def _public_base_url() -> str:
    base = getattr(settings, "PUBLIC_BASE_URL", None) or "http://localhost:8000"
    return str(base).rstrip("/")


def _export_url(filename: str) -> str:
    return f"{_public_base_url()}/static/exports/{filename}"


def _parse_markdown_blocks(md: str) -> Iterable[Tuple[str, str]]:
    """
    输出 (kind, text):
    - ("h1"|"h2"|"h3", title)
    - ("p", paragraph)
    - ("li", bullet)
    """
    lines = (md or "").replace("\r\n", "\n").replace("\r", "\n").split("\n")
    buf: list[str] = []

    def flush_paragraph():
        nonlocal buf
        if not buf:
            return
        p = "\n".join(buf).strip()
        buf = []
        if p:
            yield ("p", p)

    for raw in lines:
        ln = (raw or "").rstrip()
        if not ln.strip():
            yield from flush_paragraph()
            continue
        m = re.match(r"^(#{1,3})\s+(.*)$", ln.strip())
        if m:
            yield from flush_paragraph()
            level = len(m.group(1))
            title = (m.group(2) or "").strip()
            if level == 1:
                yield ("h1", title)
            elif level == 2:
                yield ("h2", title)
            else:
                yield ("h3", title)
            continue
        m2 = re.match(r"^[-*]\s+(.*)$", ln.strip())
        if m2:
            yield from flush_paragraph()
            yield ("li", (m2.group(1) or "").strip())
            continue
        buf.append(ln)
    yield from flush_paragraph()


def _ensure_python_docx() -> Any:
    try:
        import docx  # type: ignore

        return docx
    except Exception as e:  # pragma: no cover
        raise RuntimeError(
            "缺少依赖：python-docx。请在后端环境安装：pip install python-docx"
        ) from e


def _apply_template(doc: Any, template_style: str) -> None:
    """
    minimal：仅设置 Normal/Heading 样式的字号和中文字体（可用则用）。
    """
    style_key = (template_style or "formal").strip().lower()
    normal = doc.styles["Normal"]
    normal_font = normal.font
    normal_font.size = docx.shared.Pt(11)  # type: ignore[name-defined]

    # 字体设置在不同环境可能失败（缺字体/平台差异），容错即可
    try:
        if style_key == "simple":
            normal_font.name = "Arial"
        else:
            normal_font.name = "宋体"
    except Exception:
        pass

    for name, size_pt in (("Heading 1", 18), ("Heading 2", 15), ("Heading 3", 13)):
        try:
            st = doc.styles[name]
            st.font.size = docx.shared.Pt(size_pt)  # type: ignore[name-defined]
            if style_key != "simple":
                st.font.name = "宋体"
        except Exception:
            pass


async def execute(**kwargs: Any) -> str:
    """
    将 markdown 导出为 docx/pdf，文件落地到 backend/static/exports，并返回绝对访问 URL。
    """
    docx_mod = _ensure_python_docx()
    # 延迟绑定，避免 import 失败时影响模块加载
    global docx  # noqa: PLW0603
    docx = docx_mod

    markdown = str(kwargs.get("markdown") or "").strip()
    if not markdown:
        return "导出失败：Markdown 内容为空。"

    file_format = str(kwargs.get("file_format") or "docx").strip().lower()
    template_style = str(kwargs.get("template_style") or "formal").strip().lower()
    company_name = _guess_company_name(str(kwargs.get("company_name") or ""), markdown)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    suffix = uuid.uuid4().hex[:8]
    base_name = f"{company_name}_{ts}_{suffix}"
    base_name = _safe_filename_part(base_name) or f"report_{ts}_{suffix}"

    exports_dir = _exports_dir()
    exports_dir.mkdir(parents=True, exist_ok=True)

    docx_filename = f"{base_name}.docx"
    docx_path = exports_dir / docx_filename

    document = docx.Document()
    _apply_template(document, template_style)

    for kind, text in _parse_markdown_blocks(markdown):
        if not text:
            continue
        if kind == "h1":
            document.add_heading(text, level=1)
        elif kind == "h2":
            document.add_heading(text, level=2)
        elif kind == "h3":
            document.add_heading(text, level=3)
        elif kind == "li":
            document.add_paragraph(text, style="List Bullet")
        else:
            for para in text.split("\n"):
                p = para.strip()
                if p:
                    document.add_paragraph(p)

    document.save(str(docx_path))

    if file_format == "docx":
        return _export_url(docx_filename)

    if file_format == "pdf":
        try:
            from docx2pdf import convert  # type: ignore
        except Exception as e:
            return (
                "已生成 DOCX，但缺少 PDF 转换依赖：docx2pdf。"
                "请安装：pip install docx2pdf，然后重试导出 PDF。\n\n"
                f"DOCX 下载：{_export_url(docx_filename)}"
            )

        pdf_filename = f"{base_name}.pdf"
        pdf_path = exports_dir / pdf_filename
        # docx2pdf 仅同步，且 Windows 需要本机 Word；这里直接调用即可
        try:
            convert(str(docx_path), str(pdf_path))
        except Exception as e:
            return (
                f"已生成 DOCX，但 PDF 转换失败：{e}\n\n"
                f"DOCX 下载：{_export_url(docx_filename)}"
            )
        return _export_url(pdf_filename)

    return (
        f"不支持的导出格式：{file_format}（仅支持 docx/pdf）。\n\n"
        f"DOCX 下载：{_export_url(docx_filename)}"
    )

