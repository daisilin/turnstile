from __future__ import annotations

import os

import pytest

from turnstile import TurnstileClient, TrainingSequencesResponse

TURNSTILE_URL = os.environ.get("TURNSTILE_URL")

pytestmark = pytest.mark.skipif(
    TURNSTILE_URL is None,
    reason="TURNSTILE_URL not set; skipping integration tests",
)


class TestIntegration:
    def test_health(self):
        with TurnstileClient(base_url=TURNSTILE_URL) as client:
            client.health()

    def test_get_training_sequences_returns_response(self):
        with TurnstileClient(base_url=TURNSTILE_URL) as client:
            group = client.create_group()
            result = client.get_training_sequences(group.group_id)
            assert isinstance(result, TrainingSequencesResponse)
            assert isinstance(result.sequences, list)
