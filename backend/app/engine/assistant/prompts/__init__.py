"""助手提示词：静态壳、本轮指令、会话回顾、预算收尾。

检索能力自己的提示词（HyDE）留在 ``assistant/search/prompts/``；本目录只随问答
助手演进。``load_prompt`` 自带 LRU，开发期改完需重启进程。
"""

from __future__ import annotations

from pathlib import Path

from app.engine.core.load_prompt import load_prompt

PROMPTS_DIR = Path(__file__).resolve().parent


def load_assistant_prompt(name: str) -> str:
    """读取本目录下的提示词文件（``{name}.prompt``）。"""
    return load_prompt(name, prompts_dir=PROMPTS_DIR)


__all__ = ["PROMPTS_DIR", "load_assistant_prompt"]
