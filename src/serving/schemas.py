from __future__ import annotations

from pydantic import BaseModel, Field


class RecommendRequest(BaseModel):
    user_id: int
    context: dict = Field(default_factory=dict)


class RecommendedItem(BaseModel):
    item_id: int
    p_click: float = Field(ge=0.0, le=1.0)
    e_value: float = Field(ge=0.0)
    final_score: float


class RecommendResponse(BaseModel):
    user_id: int
    items: list[RecommendedItem]
    retrieval_latency_ms: float
    ranking_latency_ms: float
    total_latency_ms: float
    cache_hit: bool

