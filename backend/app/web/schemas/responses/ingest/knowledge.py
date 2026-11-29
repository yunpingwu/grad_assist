"""知识库响应模型（HTTP 出参）。"""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel


class KnowledgeBaseResponse(BaseModel):
    """对客户端只暴露逻辑 KB；物理 collection 与内部计数细节不返回。"""

    id: str
    name: str
    description: str
    status: str
    document_count: int
    created_at: datetime
    updated_at: datetime


class KnowledgeDocumentResponse(BaseModel):
    """KB 内一份已入库文档的展示信息；不暴露 Milvus 内部字段。"""

    doc_id: str
    filename: str
    chunk_count: int
    created_at: datetime
    updated_at: datetime
