"""轻量性能打点：用 print 输出到后端终端，可用环境变量开关。"""

from __future__ import annotations

import os
from contextlib import asynccontextmanager, contextmanager
from time import perf_counter
from typing import Any, Dict, Optional


def perf_enabled() -> bool:
    # 1) 环境变量显式覆盖（最优先）
    raw = os.getenv("FINSIGHT_PERF")
    if raw is not None:
        v = (raw or "").strip().lower()
        return v in ("1", "true", "yes", "y", "on")
    # 2) settings 默认值（本项目默认开启，避免启动方式导致 env 丢失）
    try:
        from app.core.config import settings

        return bool(getattr(settings, "PERF_LOGGING", True))
    except Exception:
        return True


def _fmt_meta(meta: Optional[Dict[str, Any]]) -> str:
    if not meta:
        return ""
    parts: list[str] = []
    for k, v in meta.items():
        if v is None:
            continue
        s = str(v)
        if len(s) > 160:
            s = s[:160] + "..."
        parts.append(f"{k}={s}")
    return (" " + " ".join(parts)) if parts else ""


@contextmanager
def perf_block(label: str, *, rid: str | None = None, meta: Optional[Dict[str, Any]] = None):
    """同步打点。"""
    if not perf_enabled():
        yield
        return
    t0 = perf_counter()
    try:
        yield
    finally:
        ms = (perf_counter() - t0) * 1000.0
        rid_s = f" rid={rid}" if rid else ""
        print(f"[PERF]{rid_s} {label} {ms:.1f}ms{_fmt_meta(meta)}")


@asynccontextmanager
async def aperf_block(label: str, *, rid: str | None = None, meta: Optional[Dict[str, Any]] = None):
    """异步打点。"""
    if not perf_enabled():
        yield
        return
    t0 = perf_counter()
    try:
        yield
    finally:
        ms = (perf_counter() - t0) * 1000.0
        rid_s = f" rid={rid}" if rid else ""
        print(f"[PERF]{rid_s} {label} {ms:.1f}ms{_fmt_meta(meta)}")

