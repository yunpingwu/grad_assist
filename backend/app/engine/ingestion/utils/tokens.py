"""切分用的 token 计数。

生产环境用本地 BGE-M3 tokenizer 精确计数；模型目录不存在（CI/测试）时退化为
确定性近似，并在 chunk manifest 里标注 token_counter，避免静默换口径。
"""

from __future__ import annotations

import math
from functools import lru_cache
from pathlib import Path
from typing import Protocol

from app.engine.config import embedding_config
from app.engine.core import logger


class TokenCounter(Protocol):
    name: str

    def count(self, text: str) -> int: ...


class ApproxTokenCounter:
    """无 tokenizer 时的确定性近似：中文教材实测约 0.7 token/字。"""

    name = "approx"

    def count(self, text: str) -> int:
        return 0 if not text else max(1, math.ceil(len(text) * 0.7))


class BgeM3TokenCounter:
    name = "bge-m3"

    def __init__(self, tokenizer) -> None:
        self._tokenizer = tokenizer

    def count(self, text: str) -> int:
        return 0 if not text else len(self._tokenizer.encode(text, add_special_tokens=False))


@lru_cache(maxsize=1)
def get_token_counter() -> TokenCounter:
    path = embedding_config.model_path
    if path and Path(path).is_dir():
        try:
            from transformers import AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
            return BgeM3TokenCounter(tokenizer)
        except Exception as exc:
            logger.warning(f"BGE-M3 tokenizer 加载失败，改用近似计数: {exc}")
    else:
        logger.warning(f"BGE-M3 模型目录不存在，切分改用近似 token 计数: {path!r}")
    return ApproxTokenCounter()
