from __future__ import annotations

import httpx
import pytest
import respx

from turnstile.client import TurnstileClient
from turnstile.types import CreateGroupResponse, TrainingSequence, TrainingSequencesResponse


class TestHealth:
    @respx.mock
    def test_health_success(self):
        respx.get("http://localhost:8080/health").mock(
            return_value=httpx.Response(200)
        )
        client = TurnstileClient(base_url="http://localhost:8080")
        client.health()

    @respx.mock
    def test_health_server_error(self):
        respx.get("http://localhost:8080/health").mock(
            return_value=httpx.Response(500)
        )
        client = TurnstileClient(base_url="http://localhost:8080")
        with pytest.raises(httpx.HTTPStatusError):
            client.health()


class TestGetTrainingSequences:
    @respx.mock
    def test_single_sequence(self):
        respx.get(
            "http://localhost:8080/group/my_group/v1/training/sequences"
        ).mock(
            return_value=httpx.Response(
                200,
                json={
                    "sequences": [
                        {
                            "tokens": [10, 20, 30, 40, 50],
                            "logprobs": [-0.5, -1.2, -0.3],
                            "segment_info": [[False, 2], [True, 3]],
                            "weight_versions": [[0, "default"], [3, "2"]],
                            "routed_experts": "AQAAAAIAAAA=",
                        }
                    ]
                },
            )
        )
        client = TurnstileClient(base_url="http://localhost:8080")
        result = client.get_training_sequences("my_group")
        assert result == TrainingSequencesResponse(
            sequences=[
                TrainingSequence(
                    tokens=[10, 20, 30, 40, 50],
                    logprobs=[-0.5, -1.2, -0.3],
                    segment_info=[(False, 2), (True, 3)],
                    weight_versions=[(0, "default"), (3, "2")],
                    routed_experts="AQAAAAIAAAA=",
                )
            ]
        )

    @respx.mock
    def test_multiple_sequences(self):
        respx.get(
            "http://localhost:8080/group/batch_group/v1/training/sequences"
        ).mock(
            return_value=httpx.Response(
                200,
                json={
                    "sequences": [
                        {
                            "tokens": [1, 2, 3],
                            "logprobs": [-0.1],
                            "segment_info": [[False, 2], [True, 1]],
                        },
                        {
                            "tokens": [4, 5, 6, 7],
                            "logprobs": [-0.2, -0.3],
                            "segment_info": [[False, 2], [True, 2]],
                        },
                    ]
                },
            )
        )
        client = TurnstileClient(base_url="http://localhost:8080")
        result = client.get_training_sequences("batch_group")
        assert len(result.sequences) == 2
        assert result.sequences[0].tokens == [1, 2, 3]
        assert result.sequences[1].tokens == [4, 5, 6, 7]

    @respx.mock
    def test_empty_sequences(self):
        respx.get(
            "http://localhost:8080/group/empty_group/v1/training/sequences"
        ).mock(
            return_value=httpx.Response(200, json={"sequences": []})
        )
        client = TurnstileClient(base_url="http://localhost:8080")
        result = client.get_training_sequences("empty_group")
        assert result == TrainingSequencesResponse(sequences=[])

    @respx.mock
    def test_non_200_response(self):
        respx.get(
            "http://localhost:8080/group/bad..id/v1/training/sequences"
        ).mock(return_value=httpx.Response(400))
        client = TurnstileClient(base_url="http://localhost:8080")
        with pytest.raises(httpx.HTTPStatusError):
            client.get_training_sequences("bad..id")


class TestCreateGroup:
    @respx.mock
    def test_create_group(self):
        respx.post("http://localhost:8080/v1/create_group").mock(
            return_value=httpx.Response(
                200,
                json={
                    "group_id": "4f4ff8db-f05f-47a5-af43-73824f60a071",
                    "max_trajectory_tokens": 4096,
                },
            )
        )
        client = TurnstileClient(base_url="http://localhost:8080")

        result = client.create_group(max_trajectory_tokens=4096)

        assert result == CreateGroupResponse(
            group_id="4f4ff8db-f05f-47a5-af43-73824f60a071",
            max_trajectory_tokens=4096,
        )

    @respx.mock
    def test_create_group_unlimited(self):
        respx.post("http://localhost:8080/v1/create_group").mock(
            return_value=httpx.Response(
                200,
                json={
                    "group_id": "4f4ff8db-f05f-47a5-af43-73824f60a071",
                    "max_trajectory_tokens": None,
                },
            )
        )
        client = TurnstileClient(base_url="http://localhost:8080")

        result = client.create_group()

        assert result.max_trajectory_tokens is None

    @respx.mock
    def test_non_200_response(self):
        respx.post("http://localhost:8080/v1/create_group").mock(
            return_value=httpx.Response(400)
        )
        client = TurnstileClient(base_url="http://localhost:8080")
        with pytest.raises(httpx.HTTPStatusError):
            client.create_group(max_trajectory_tokens=0)


class TestClientLifecycle:
    @respx.mock
    def test_context_manager(self):
        respx.get("http://localhost:8080/health").mock(
            return_value=httpx.Response(200)
        )
        with TurnstileClient(base_url="http://localhost:8080") as client:
            client.health()

    def test_custom_base_url(self):
        client = TurnstileClient(base_url="http://example.com:9090")
        assert client._base_url == "http://example.com:9090"
        client.close()

    def test_trailing_slash_stripped(self):
        client = TurnstileClient(base_url="http://localhost:8080/")
        assert client._base_url == "http://localhost:8080"
        client.close()
