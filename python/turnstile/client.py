from __future__ import annotations

import httpx

from turnstile.types import CreateGroupResponse, TrainingSequencesResponse


class TurnstileClient:
    def __init__(self, base_url: str = "http://localhost:8080") -> None:
        self._base_url = base_url.rstrip("/")
        self._client = httpx.Client(base_url=self._base_url)

    def health(self) -> None:
        response = self._client.get("/health")
        response.raise_for_status()

    def create_group(
        self,
        max_trajectory_tokens: int | None = None,
    ) -> CreateGroupResponse:
        response = self._client.post(
            "/v1/create_group",
            json={"max_trajectory_tokens": max_trajectory_tokens},
        )
        response.raise_for_status()
        return CreateGroupResponse.model_validate(response.json())

    def get_training_sequences(self, group_id: str) -> TrainingSequencesResponse:
        response = self._client.get(
            f"/group/{group_id}/v1/training/sequences"
        )
        response.raise_for_status()
        return TrainingSequencesResponse.model_validate(response.json())

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> TurnstileClient:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()
