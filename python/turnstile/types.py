from __future__ import annotations

from pydantic import BaseModel, Field


class TrainingImage(BaseModel):
    image_ref_hex: str
    bytes: str


class TrainingProcessedImage(BaseModel):
    image_ref_hex: str
    processor_family: str
    image_grid_thw: list[int]
    pixel_values_shape: list[int]
    pixel_values_fp32: str


class TrainingSequence(BaseModel):
    tokens: list[int]
    logprobs: list[float]
    segment_info: list[tuple[bool, int]]
    weight_versions: list[tuple[int, str]] = Field(default_factory=list)
    routed_experts: str | None = None
    images: list[TrainingImage] = Field(default_factory=list)
    processed_images: list[TrainingProcessedImage] = Field(default_factory=list)


class TrainingSequencesResponse(BaseModel):
    sequences: list[TrainingSequence]


class CreateGroupResponse(BaseModel):
    group_id: str
    max_trajectory_tokens: int | None = None
