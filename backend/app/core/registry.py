"""
统一的工具注册中心（给 LangGraph 节点使用）。

目标：
- 节点侧不直接 import 具体抓取函数/工具；
- 工具来源来自 `backend/app/skills/<skill>/SKILL.md + handler.py`（文件发现式技能）。

未来扩展：
只要往 `backend/app/skills/` 丢一个新文件夹并写好 `SKILL.md` 与 `handler.py`，即可被自动发现并可被节点动态绑定与执行。
"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional

from langchain_core.tools import BaseTool

from app.core.skill_loader import store as _skill_store


def skill_registry():
    """返回 SKILL.md 技能仓库（SkillStore）。"""
    return _skill_store


def langchain_tools() -> List[BaseTool]:
    """
    返回当前系统可用的所有 LangChain tool（用于 llm.bind_tools）。

    当前实现：
    - 动态 Skills → StructuredTool
    """
    return list(_skill_store.as_langchain_tools())


async def execute_tool_by_name(name: str, args: Optional[Dict[str, Any]] = None) -> Any:
    """
    按 tool name 执行（SKILL.md 技能）。
    """
    args = args or {}

    def _args_brief(a: Dict[str, Any]) -> str:
        # 仅打印关键字段，避免日志过长/泄露敏感信息（如未来接入 API Key 类参数）
        keep = ("ticker", "code_6", "days", "query", "text", "knowledge_base_name")
        brief: Dict[str, Any] = {}
        for k in keep:
            if k in a:
                v = a.get(k)
                if isinstance(v, str) and len(v) > 120:
                    v = v[:120] + "..."
                brief[k] = v
        if not brief:
            brief = {"keys": sorted(list(a.keys()))[:12]}
        return str(brief)

    t0 = time.perf_counter()
    try:
        print(f"[ToolRegistry] SkillMD -> {name} args={_args_brief(args)}")
        out = await _skill_store.execute(name, args)
        dt = (time.perf_counter() - t0) * 1000.0
        print(f"[ToolRegistry] SkillMD OK {name} ({dt:.0f}ms)")
        return out
    except KeyError as e:
        dt = (time.perf_counter() - t0) * 1000.0
        print(f"[ToolRegistry] SkillMD MISS {name} ({dt:.0f}ms)")
        raise
    except Exception as e:
        dt = (time.perf_counter() - t0) * 1000.0
        print(f"[ToolRegistry] SkillMD ERR {name} ({dt:.0f}ms) err={e}")
        raise

