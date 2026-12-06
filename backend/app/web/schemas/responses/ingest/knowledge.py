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


class KnowledgeBasePageResponse(BaseModel):
    """知识库列表分页响应：total 是 KB 数，total_documents 是全量文档合计（概览卡片用）。"""

    items: list[KnowledgeBaseResponse]
    total: int
    page: int
    page_size: int
    total_documents: int


class KnowledgeDocumentResponse(BaseModel):
    """KB 内一份已入库文档的展示信息；不暴露 Milvus 内部字段。"""

    doc_id: str
    filename: str
    chunk_count: int
    created_at: datetime
    updated_at: datetime


class KnowledgeDocumentPageResponse(BaseModel):
    """资料列表分页响应：items 为当前页，total 用于分页器。"""

    items: list[KnowledgeDocumentResponse]
    total: int
    page: int
    page_size: int
