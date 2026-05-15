import os
from collections.abc import Generator

import openai
import pytest

import turnstile

MODEL: str = os.environ.get("MODEL_NAME", "Qwen/Qwen2.5-0.5B-Instruct")
BACKEND_URL: str = os.environ.get("BACKEND_URL", "http://localhost:30000")


def segment_mask(seq: turnstile.TrainingSequence) -> list[bool]:
    mask: list[bool] = []
    previous: bool | None = None
    for is_output, length in seq.segment_info:
        assert length > 0
        assert is_output != previous
        mask.extend([is_output] * length)
        previous = is_output
    assert len(mask) == len(seq.tokens)
    return mask


@pytest.fixture(scope="session")
def proxy() -> Generator[turnstile.Proxy]:
    with turnstile.Proxy(backend_url=BACKEND_URL, model=MODEL) as p:
        yield p


@pytest.fixture()
def group_id(proxy: turnstile.Proxy) -> str:
    return proxy.create_group()


@pytest.fixture()
def oai(proxy: turnstile.Proxy, group_id: str) -> openai.OpenAI:
    return openai.OpenAI(
        base_url=f"http://{proxy.addr}/group/{group_id}/v1",
        api_key="unused",
    )
