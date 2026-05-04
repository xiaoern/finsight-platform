"""请求内流式消息总线（进程内）：用于把节点内部 astream 的 chunk 推送到 SSE。"""

from __future__ import annotations

import asyncio
from typing import Dict

# rid -> queue[text]
_QUEUES: Dict[str, "asyncio.Queue[str]"] = {}


def get_queue(rid: str) -> "asyncio.Queue[str]":
    q = _QUEUES.get(rid)
    if q is None:
        q = asyncio.Queue()
        _QUEUES[rid] = q
    return q


def remove_queue(rid: str) -> None:
    _QUEUES.pop(rid, None)


async def publish(rid: str, text: str) -> None:
    if not rid or not text:
        return
    q = get_queue(rid)
    await q.put(text)

