"""混合召回守卫测试：仅验证空查询拦截（真实检索依赖 Milvus + embedding）。"""

import asyncio

import pytest

from app.engine.assistant.search.dense import search_by_query_in_collection


def test_search_by_query_rejects_empty_query() -> None:
    with pytest.raises(ValueError, match="检索问句为空"):
        asyncio.run(search_by_query_in_collection("kb_test", ""))
