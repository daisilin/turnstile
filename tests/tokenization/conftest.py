from pathlib import Path

import pytest
from transformers import AutoProcessor

MODEL_CONFIGS: dict[str, str] = {
    "qwen2_5_0_5b_instruct": "Qwen/Qwen2.5-0.5B-Instruct",
    "qwen3_0_6b": "Qwen/Qwen3-0.6B",
}

FIXTURES_DIR = (
    Path(__file__).resolve().parent.parent.parent
    / "crates"
    / "turnstile-core"
    / "tests"
    / "fixtures"
    / "tokenization"
)

_processor_cache: dict[str, AutoProcessor] = {}


def get_processor(hf_id: str) -> AutoProcessor:
    if hf_id not in _processor_cache:
        _processor_cache[hf_id] = AutoProcessor.from_pretrained(hf_id)
    return _processor_cache[hf_id]


def discover_fixture_cases() -> list[tuple[str, str]]:
    """Walk fixture directories and return (case_name, alias) pairs."""
    cases = []
    for case_dir in sorted(FIXTURES_DIR.iterdir()):
        if not case_dir.is_dir():
            continue
        for model_dir in sorted(case_dir.iterdir()):
            if not model_dir.is_dir():
                continue
            alias = model_dir.name
            if alias in MODEL_CONFIGS and (model_dir / "tokens.json").exists():
                cases.append((case_dir.name, alias))
    return cases


def pytest_generate_tests(metafunc: pytest.Metafunc) -> None:
    if "case_name" in metafunc.fixturenames and "alias" in metafunc.fixturenames:
        cases = discover_fixture_cases()
        metafunc.parametrize(
            "case_name,alias",
            cases,
            ids=[f"{case}-{alias}" for case, alias in cases],
        )
