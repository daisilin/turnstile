from __future__ import annotations

from pydantic import BaseModel


class TrainingSequence(BaseModel):
    tokens: list[int]
    logprobs: list[float]
    mask: list[bool]


class TrainingSequencesResponse(BaseModel):
    sequences: list[TrainingSequence]
