"""SSE 帧编码：只做序列化与 ``data: ...\\n\\n``，事件语义在 assistant/events 与 web/services。"""

from __future__ import annotations

import json


def format_sse(event: dict) -> str:
    """把领域事件编码成一帧 SSE；中文不转义，便于前端直接展示。"""
    return f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
