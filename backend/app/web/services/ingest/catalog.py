"""教材目录查询：兼容旧 ``/list``，直接读 Milvus 注册的教材集合。"""

from app.engine.retrieval.store import list_textbooks as list_textbooks

__all__ = ["list_textbooks"]
