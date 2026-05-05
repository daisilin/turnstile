"""Verify that Python MODEL_CONFIGS stays in sync with the Rust source."""

import re
from pathlib import Path

from conftest import MODEL_CONFIGS

RUST_LIB = (
    Path(__file__).resolve().parent.parent.parent
    / "crates"
    / "turnstile-core"
    / "src"
    / "lib.rs"
)


def test_model_configs_match_rust() -> None:
    source = RUST_LIB.read_text()

    rust_configs: dict[str, str] = {}
    for m in re.finditer(
        r'ModelConfig\s*\{\s*alias:\s*"([^"]+)",\s*hf_id:\s*"([^"]+)"', source
    ):
        rust_configs[m.group(1)] = m.group(2)

    assert rust_configs, "failed to parse any ModelConfig entries from lib.rs"
    assert MODEL_CONFIGS == rust_configs, (
        f"MODEL_CONFIGS out of sync with Rust:\n"
        f"  Python: {MODEL_CONFIGS}\n"
        f"  Rust:   {rust_configs}"
    )
