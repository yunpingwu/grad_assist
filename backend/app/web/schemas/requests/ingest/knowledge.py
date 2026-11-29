"""知识库请求模型（HTTP 入参）。"""

from __future__ import annotations

from pydantic import BaseModel, Field


class KnowledgeBaseCreateRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=255)
    description: str = Field(default="", max_length=4000)


class KnowledgeBaseUpdateRequest(BaseModel):
    """PATCH 语义：只改传入字段，两个都不传等于 no-op。"""

    name: str | None = Field(default=None, min_length=1, max_length=255)
    description: str | None = Field(default=None, max_length=4000)
