from __future__ import annotations

from pydantic import BaseModel, Field


class TrainingSequence(BaseModel):
    tokens: list[int]
    logprobs: list[float]
    mask: list[bool]
    weight_versions: list[tuple[int, str]] = Field(default_factory=list)
    routed_experts: str | None = None


class TrainingSequencesResponse(BaseModel):
    sequences: list[TrainingSequence]
