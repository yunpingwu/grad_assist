"""HyDE 守卫测试：仅验证空查询拦截（真实生成依赖 LLM 凭据）。"""

import asyncio

import pytest

from app.engine.assistant.search.hyde import hyde_doc_generate


def test_hyde_doc_generate_rejects_empty_query() -> None:
    with pytest.raises(ValueError, match="检索问句为空"):
        asyncio.run(hyde_doc_generate(""))
