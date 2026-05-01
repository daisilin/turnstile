import os
import uuid
from collections.abc import Generator

import openai
import pytest

import turnstile

MODEL: str = os.environ.get("MODEL_NAME", "Qwen/Qwen2.5-0.5B-Instruct")
BACKEND_URL: str = os.environ.get("BACKEND_URL", "http://localhost:30000")


@pytest.fixture(scope="session")
def proxy() -> Generator[turnstile.Proxy]:
    with turnstile.Proxy(backend_url=BACKEND_URL, model=MODEL) as p:
        yield p


@pytest.fixture()
def group_id() -> str:
    return f"pytest-{uuid.uuid4().hex[:12]}"


@pytest.fixture()
def oai(proxy: turnstile.Proxy, group_id: str) -> openai.OpenAI:
    return openai.OpenAI(
        base_url=f"http://{proxy.addr}/group/{group_id}/v1",
        api_key="unused",
    )
