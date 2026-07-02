from pathlib import Path
from typing import Any

import pytest
from transformers import AutoProcessor, AutoTokenizer

MODEL_CONFIGS: dict[str, str] = {
    "qwen2_5_0_5b_instruct": "Qwen/Qwen2.5-0.5B-Instruct",
    "qwen1_5_moe_a2_7b_chat": "Qwen/Qwen1.5-MoE-A2.7B-Chat",
    "qwen3_0_6b": "Qwen/Qwen3-0.6B",
    "qwen3_vl_2b_instruct": "Qwen/Qwen3-VL-2B-Instruct",
    "qwen3_vl_32b_thinking": "Qwen/Qwen3-VL-32B-Thinking",
    "glm4_5_air": "zai-org/GLM-4.5-Air",
}

FIXTURES_DIR = (
    Path(__file__).resolve().parent.parent.parent
    / "crates"
    / "turnstile-core"
    / "tests"
    / "fixtures"
    / "tokenization"
)

_processor_cache: dict[str, Any] = {}
_full_processor_cache: dict[str, Any] = {}


def get_processor(hf_id: str) -> Any:
    if hf_id not in _processor_cache:
        if hf_id in {
            "Qwen/Qwen3-VL-2B-Instruct",
            "Qwen/Qwen3-VL-32B-Thinking",
            "zai-org/GLM-4.5-Air",
        }:
            _processor_cache[hf_id] = AutoTokenizer.from_pretrained(
                hf_id,
                trust_remote_code=True,
            )
        else:
            _processor_cache[hf_id] = AutoProcessor.from_pretrained(
                hf_id,
                trust_remote_code=True,
            )
    return _processor_cache[hf_id]


def get_full_processor(hf_id: str) -> Any:
    if hf_id not in _full_processor_cache:
        _full_processor_cache[hf_id] = AutoProcessor.from_pretrained(
            hf_id,
            trust_remote_code=True,
        )
    return _full_processor_cache[hf_id]


def alias_for_model(model: str) -> str:
    for alias, hf_id in MODEL_CONFIGS.items():
        if hf_id == model:
            return alias
    raise AssertionError(f"unknown fixture model: {model}")


def discover_fixture_cases() -> list[tuple[str, str]]:
    """Walk fixture directories and return (case_name, request file stem) pairs."""
    cases = []
    for case_dir in sorted(FIXTURES_DIR.iterdir()):
        if not case_dir.is_dir():
            continue
        for request_path in sorted(case_dir.glob("request_*.json")):
            if not request_path.is_file():
                continue
            cases.append((case_dir.name, request_path.stem))
    return cases


def pytest_generate_tests(metafunc: pytest.Metafunc) -> None:
    if "case_name" in metafunc.fixturenames and "request_name" in metafunc.fixturenames:
        cases = discover_fixture_cases()
        metafunc.parametrize(
            "case_name,request_name",
            cases,
            ids=[f"{case}-{request_name}" for case, request_name in cases],
        )
