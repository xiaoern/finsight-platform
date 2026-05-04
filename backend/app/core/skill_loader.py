"""
SKILL.md 范式的技能加载器（文件发现式）。

目录约定（每个技能一个文件夹）：
backend/app/skills/<skill_dir>/
  - SKILL.md   # 含 YAML metadata（工具名、描述、参数定义）
  - handler.py # 必须导出 async execute(**kwargs) -> str/Any

输出：
- 将每个技能封装为 LangChain StructuredTool（支持 bind_tools）
- 提供按 name 动态执行 execute 的入口

实现目标：
- 不引入额外依赖（优先使用极简 YAML 解析；若环境有 PyYAML 则自动使用）
"""

from __future__ import annotations

import asyncio
import importlib.util
import os
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Awaitable, Callable, Dict, List, Optional, Tuple

from pydantic import BaseModel, Field, create_model
from langchain_core.tools import StructuredTool


class SkillLoadError(RuntimeError):
    pass


@dataclass(frozen=True)
class SkillArg:
    name: str
    type: str = "string"  # string|int|float|bool|object
    description: str = ""
    required: bool = True
    default: Any = None


@dataclass(frozen=True)
class LoadedSkill:
    name: str
    description: str
    args: List[SkillArg]
    execute: Callable[..., Awaitable[Any]]
    source_dir: str


def _skills_root() -> Path:
    # backend/app/core/skill_loader.py -> backend/app/skills
    return Path(__file__).resolve().parents[1] / "skills"


def _read_text(p: Path) -> str:
    return p.read_text(encoding="utf-8")


def _extract_yaml_block(md: str) -> str:
    """
    支持两种写法（优先 fenced yaml）：
    1) ```yaml ... ```
    2) --- ... ---（frontmatter）
    """
    m = re.search(r"```yaml\s*([\s\S]*?)\s*```", md, flags=re.IGNORECASE)
    if m:
        return m.group(1).strip()
    fm = re.search(r"^\s*---\s*\n([\s\S]*?)\n---\s*$", md, flags=re.MULTILINE)
    if fm:
        return fm.group(1).strip()
    raise SkillLoadError("SKILL.md missing YAML block (```yaml ... ``` or frontmatter).")


def _parse_yaml_minimal(yaml_text: str) -> Dict[str, Any]:
    """
    极简 YAML 解析器（仅支持我们生成的结构）。
    若环境有 PyYAML，则优先使用。
    """
    try:
        import yaml  # type: ignore

        obj = yaml.safe_load(yaml_text)
        return obj if isinstance(obj, dict) else {}
    except Exception:
        pass

    # minimal: 支持顶层 key: value 与 args: 列表（- name: ...）
    lines = [ln.rstrip("\n") for ln in yaml_text.splitlines()]
    out: Dict[str, Any] = {}
    i = 0
    while i < len(lines):
        ln = lines[i].strip()
        if not ln or ln.startswith("#"):
            i += 1
            continue
        if ln.startswith("args:"):
            args: List[Dict[str, Any]] = []
            i += 1
            cur: Dict[str, Any] = {}
            while i < len(lines):
                raw = lines[i]
                s = raw.strip()
                if not s:
                    i += 1
                    continue
                if not raw.startswith(" "):  # next top-level
                    break
                if s.startswith("- "):
                    if cur:
                        args.append(cur)
                        cur = {}
                    s = s[2:]
                if ":" in s:
                    k, v = s.split(":", 1)
                    k = k.strip()
                    v = v.strip()
                    # bool/int/float/null/simple string
                    if v.lower() in ("true", "false"):
                        val: Any = v.lower() == "true"
                    elif v.lower() in ("null", "none", "~", ""):
                        val = None
                    else:
                        try:
                            val = int(v)
                        except Exception:
                            try:
                                val = float(v)
                            except Exception:
                                val = v.strip('"').strip("'")
                    cur[k] = val
                i += 1
            if cur:
                args.append(cur)
            out["args"] = args
            continue
        if ":" in ln:
            k, v = ln.split(":", 1)
            k = k.strip()
            v = v.strip()
            out[k] = v.strip('"').strip("'")
        i += 1
    return out


def _coerce_args(raw: Any) -> List[SkillArg]:
    if not raw:
        return []
    if not isinstance(raw, list):
        return []
    out: List[SkillArg] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        name = str(item.get("name") or "").strip()
        if not name:
            continue
        out.append(
            SkillArg(
                name=name,
                type=str(item.get("type") or "string").strip(),
                description=str(item.get("description") or "").strip(),
                required=bool(item.get("required", True)),
                default=item.get("default", None),
            )
        )
    return out


def _arg_type(t: str):
    k = (t or "string").strip().lower()
    if k in ("str", "string", "text"):
        return str
    if k in ("int", "integer"):
        return int
    if k in ("float", "number", "double"):
        return float
    if k in ("bool", "boolean"):
        return bool
    return Any


def _build_args_schema(name: str, args: List[SkillArg]) -> type[BaseModel]:
    if not args:
        return create_model(f"{name}Args")  # type: ignore
    fields: Dict[str, Tuple[Any, Any]] = {}
    for a in args:
        typ = _arg_type(a.type)
        if a.required and a.default is None:
            default = ...
        else:
            default = a.default
        fields[a.name] = (
            typ,
            Field(default, description=a.description or None),
        )
    return create_model(f"{name}Args", **fields)  # type: ignore


def _load_handler_execute(handler_path: Path, module_name: str) -> Callable[..., Awaitable[Any]]:
    spec = importlib.util.spec_from_file_location(module_name, str(handler_path))
    if spec is None or spec.loader is None:
        raise SkillLoadError(f"Cannot load handler module: {handler_path}")
    mod = importlib.util.module_from_spec(spec)
    # dataclasses / typing 等在类装饰阶段可能依赖 sys.modules[__module__] 已注册
    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)  # type: ignore[attr-defined]
    fn = getattr(mod, "execute", None)
    if fn is None:
        raise SkillLoadError(f"handler.py missing async execute(): {handler_path}")
    if not asyncio.iscoroutinefunction(fn):
        raise SkillLoadError(f"execute must be async def: {handler_path}")
    return fn


def discover_skills(root: Optional[Path] = None) -> List[LoadedSkill]:
    root = root or _skills_root()
    if not root.exists():
        return []
    out: List[LoadedSkill] = []
    for child in sorted([p for p in root.iterdir() if p.is_dir()]):
        md = child / "SKILL.md"
        handler = child / "handler.py"
        if not md.exists() or not handler.exists():
            continue
        md_text = _read_text(md)
        y = _extract_yaml_block(md_text)
        meta = _parse_yaml_minimal(y)
        name = str(meta.get("name") or "").strip()
        desc = str(meta.get("description") or "").strip()
        if not name or not desc:
            raise SkillLoadError(f"Invalid SKILL.md metadata in {child}: require name/description")
        args = _coerce_args(meta.get("args"))
        module_name = f"app.skills_md.{child.name}"
        exec_fn = _load_handler_execute(handler, module_name)
        out.append(
            LoadedSkill(
                name=name,
                description=desc,
                args=args,
                execute=exec_fn,
                source_dir=str(child),
            )
        )
    return out


class SkillStore:
    """
    缓存 + 执行入口。默认在首次使用时加载，避免 import 阶段失败阻断启动。
    """

    def __init__(self) -> None:
        self._loaded_at: float = 0.0
        self._skills: Dict[str, LoadedSkill] = {}

    def reload(self) -> None:
        skills = discover_skills()
        by_name: Dict[str, LoadedSkill] = {}
        for s in skills:
            if s.name in by_name:
                raise SkillLoadError(f"Duplicate skill name: {s.name}")
            by_name[s.name] = s
        self._skills = by_name
        self._loaded_at = time.time()

    def ensure_loaded(self) -> None:
        if not self._skills:
            self.reload()

    def list(self) -> List[LoadedSkill]:
        self.ensure_loaded()
        return list(self._skills.values())

    def get(self, name: str) -> Optional[LoadedSkill]:
        self.ensure_loaded()
        return self._skills.get(name)

    def as_langchain_tools(self) -> List[StructuredTool]:
        self.ensure_loaded()
        tools: List[StructuredTool] = []
        for s in self._skills.values():
            schema = _build_args_schema(s.name, s.args)

            async def runner(_skill: LoadedSkill = s, **kwargs: Any) -> Any:
                return await _skill.execute(**kwargs)

            tools.append(
                StructuredTool(
                    name=s.name,
                    description=s.description,
                    args_schema=schema,
                    coroutine=runner,
                )
            )
        return tools

    async def execute(self, name: str, args: Optional[Dict[str, Any]] = None) -> Any:
        self.ensure_loaded()
        s = self._skills.get(name)
        if s is None:
            raise KeyError(f"Skill not found: {name}")
        return await s.execute(**(args or {}))


store = SkillStore()

