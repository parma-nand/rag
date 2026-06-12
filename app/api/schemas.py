from typing import Any
from pydantic import BaseModel, Field


class AskRequest(BaseModel):
    query: str = Field(min_length=1)
    top_k: int | None = None


class AskResponse(BaseModel):
    answer: str
    contexts: list[str]
    metadata: list[dict[str, Any]]


class SearchRequest(BaseModel):
    query: str
    top_k: int | None = None


class ChunkHit(BaseModel):
    text: str
    score: float
    metadata: dict[str, Any]


class SearchResponse(BaseModel):
    results: list[ChunkHit]


class EvaluationResponse(BaseModel):
    metrics: dict[str, float]
