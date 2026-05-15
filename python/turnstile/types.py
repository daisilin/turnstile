from __future__ import annotations

from pydantic import BaseModel, Field


class TrainingSequence(BaseModel):
    tokens: list[int]
    logprobs: list[float]
    segment_info: list[tuple[bool, int]]
    weight_versions: list[tuple[int, str]] = Field(default_factory=list)
    routed_experts: str | None = None


class TrainingSequencesResponse(BaseModel):
    sequences: list[TrainingSequence]


class CreateGroupResponse(BaseModel):
    group_id: str
    max_trajectory_tokens: int | None = None
