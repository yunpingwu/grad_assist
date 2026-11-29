"""知识库物理集合命名：摄入、检索与 Web 共用的确定性标识。

放在 core 而不是 infra：它是跨层契约（写入和查询必须算出同一个 collection），
不属于任何一个客户端的连接生命周期。
"""

from __future__ import annotations

import hashlib


def knowledge_collection_name_for_kb(kb_id: str) -> str:
    """KB 的物理 collection 名：由 kb_id 确定性生成，与上传目录无关。"""
    digest = hashlib.sha1(kb_id.encode("utf-8")).hexdigest()[:16]
    return f"kb_{digest}"
