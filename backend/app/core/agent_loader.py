"""
AGENT.md 范式的角色加载器（Agent 角色插件化）。

目录约定：
backend/app/agents/roles/<node_name>/
  - AGENT.md   # 含 YAML metadata（system prompt、目标、性格、可调用技能列表等）

功能：
- 动态扫描 roles/ 并解析 AGENT.md
- 为指定 node 返回 system prompt
- 按允许技能列表从 skill_loader 取 StructuredTool，并用于 llm.bind_tools()
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.core.skill_loader import store as skill_store


class AgentLoadError(RuntimeError):
    pass


@dataclass(frozen=True)
class LoadedAgent:
    node: str
    name: str
    system_prompt: str
    goals: List[str]
    personality: List[str]
    allowed_skills: List[str]
    model: Optional[str] = None
    timeout_s: Optional[int] = None
    max_tokens: Optional[int] = None
    source_dir: str = ""

    def build_system_prompt(self) -> str:
        parts: List[str] = []
        base = (self.system_prompt or "").strip()
        if base:
            parts.append(base)
        if self.personality:
            parts.append("【性格设定】\n- " + "\n- ".join([x for x in self.personality if x]))
        if self.goals:
            parts.append("【任务目标】\n- " + "\n- ".join([x for x in self.goals if x]))
        if self.allowed_skills:
            parts.append("【可调用技能】\n- " + "\n- ".join(self.allowed_skills))
        return "\n\n".join([p for p in parts if p]).strip()


def _roles_root() -> Path:
    return Path(__file__).resolve().parents[1] / "agents" / "roles"


def _read_text(p: Path) -> str:
    return p.read_text(encoding="utf-8")


def _extract_yaml_block(md: str) -> str:
    m = re.search(r"```yaml\s*([\s\S]*?)\s*```", md, flags=re.IGNORECASE)
    if m:
        return m.group(1).strip()
    fm = re.search(r"^\s*---\s*\n([\s\S]*?)\n---\s*$", md, flags=re.MULTILINE)
    if fm:
        return fm.group(1).strip()
    raise AgentLoadError("AGENT.md missing YAML block (```yaml ... ``` or frontmatter).")


def _parse_yaml_minimal(yaml_text: str) -> Dict[str, Any]:
    try:
        import yaml  # type: ignore

        obj = yaml.safe_load(yaml_text)
        return obj if isinstance(obj, dict) else {}
    except Exception:
        pass

    lines = [ln.rstrip("\n") for ln in yaml_text.splitlines()]
    out: Dict[str, Any] = {}
    i = 0

    def _parse_list_block(start_i: int) -> tuple[list, int]:
        arr: list = []
        j = start_i
        while j < len(lines):
            raw = lines[j]
            s = raw.strip()
            if not s:
                j += 1
                continue
            if not raw.startswith(" "):
                break
            if s.startswith("- "):
                arr.append(s[2:].strip().strip('"').strip("'"))
            j += 1
        return arr, j

    while i < len(lines):
        ln = lines[i].strip()
        if not ln or ln.startswith("#"):
            i += 1
            continue
        if ":" not in ln:
            i += 1
            continue
        k, v = ln.split(":", 1)
        k = k.strip()
        v = v.strip()
        if v == "" and i + 1 < len(lines) and lines[i + 1].startswith(" "):
            arr, ni = _parse_list_block(i + 1)
            out[k] = arr
            i = ni
            continue
        out[k] = v.strip('"').strip("'")
        i += 1
    return out


def discover_agents(root: Optional[Path] = None) -> List[LoadedAgent]:
    root = root or _roles_root()
    if not root.exists():
        return []
    out: List[LoadedAgent] = []
    for child in sorted([p for p in root.iterdir() if p.is_dir()]):
        md = child / "AGENT.md"
        if not md.exists():
            continue
        meta = _parse_yaml_minimal(_extract_yaml_block(_read_text(md)))
        node = str(meta.get("node") or child.name).strip()
        name = str(meta.get("name") or node).strip()
        system_prompt = str(meta.get("system_prompt") or "").strip()
        goals = meta.get("goals") or []
        personality = meta.get("personality") or []
        allowed = meta.get("allowed_skills") or []
        model = meta.get("model")
        timeout_s = meta.get("timeout_s")
        max_tokens = meta.get("max_tokens")
        if not node:
            raise AgentLoadError(f"Invalid AGENT.md in {child}: missing node")
        if not system_prompt:
            raise AgentLoadError(f"Invalid AGENT.md in {child}: missing system_prompt")
        if not isinstance(goals, list):
            goals = []
        if not isinstance(personality, list):
            personality = []
        if not isinstance(allowed, list):
            allowed = []
        out.append(
            LoadedAgent(
                node=node,
                name=name,
                system_prompt=system_prompt,
                goals=[str(x) for x in goals if str(x).strip()],
                personality=[str(x) for x in personality if str(x).strip()],
                allowed_skills=[str(x).strip() for x in allowed if str(x).strip()],
                model=str(model).strip() if model else None,
                timeout_s=int(timeout_s) if timeout_s is not None and str(timeout_s).strip() else None,
                max_tokens=int(max_tokens) if max_tokens is not None and str(max_tokens).strip() else None,
                source_dir=str(child),
            )
        )
    return out


class AgentStore:
    def __init__(self) -> None:
        self._agents: Dict[str, LoadedAgent] = {}

    def reload(self) -> None:
        agents = discover_agents()
        by_node: Dict[str, LoadedAgent] = {}
        for a in agents:
            if a.node in by_node:
                raise AgentLoadError(f"Duplicate agent node: {a.node}")
            by_node[a.node] = a
        self._agents = by_node

    def ensure_loaded(self) -> None:
        if not self._agents:
            self.reload()

    def get(self, node: str) -> LoadedAgent:
        self.ensure_loaded()
        if node not in self._agents:
            raise KeyError(f"Agent role not found for node: {node}")
        return self._agents[node]

    def system_prompt_for(self, node: str) -> str:
        return self.get(node).build_system_prompt()

    def tools_for(self, node: str):
        """
        按 AGENT.md allowed_skills 绑定工具。
        - 若 allowed_skills 为空：默认不给任何工具（显式最小权限）。
        """
        self.ensure_loaded()
        agent = self.get(node)
        if not agent.allowed_skills:
            return []
        tools = skill_store.as_langchain_tools()
        by_name = {t.name: t for t in tools}
        missing = [n for n in agent.allowed_skills if n not in by_name]
        if missing:
            raise AgentLoadError(f"Agent {node} references missing skills: {missing}")
        return [by_name[n] for n in agent.allowed_skills]


store = AgentStore()

