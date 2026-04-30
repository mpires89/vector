from pydantic import BaseModel, Field
from typing import Optional


class ImageMetadata(BaseModel):
    filename: Optional[str] = None
    source: Optional[str] = None
    description: Optional[str] = None
    tags: Optional[list[str]] = Field(default_factory=list)
    extra: Optional[dict] = Field(default_factory=dict)


class StoreImageResponse(BaseModel):
    id: str
    embedding_dim: int
    metadata: dict


class SearchResult(BaseModel):
    id: str
    document: str
    similarity: float
    metadata: dict


class SearchResponse(BaseModel):
    query_type: str
    results: list[SearchResult]


class TextQueryRequest(BaseModel):
    query: str = Field(..., description="Natural language query to search against stored images")
    top_k: int = Field(5, ge=1, le=50)


class ListResponse(BaseModel):
    total: int
    items: list[dict]


class DeleteResponse(BaseModel):
    success: bool
    deleted_id: str
