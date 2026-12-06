"""加载指定目录下的提示词文件。"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

# 提示词文件统一后缀
PROMPT_SUFFIX = ".prompt"


@lru_cache(maxsize=128)
def load_prompt(name: str, prompts_dir: Path) -> str:
    """读取 ``{prompts_dir}/{name}.prompt``；带 lru_cache，开发期改完需重启进程。

    ``prompts_dir`` 必须由调用方显式给出：助手提示词在 ``assistant/prompts/``，
    HyDE 提示词在 ``assistant/search/prompts/``，评测提示词在 ``eval/rag/prompts/``。
    """
    path = prompts_dir / f"{name}{PROMPT_SUFFIX}"
    if not path.exists():
        raise FileNotFoundError(f"提示词文件不存在: {path}")
    return path.read_text(encoding="utf-8").strip()
