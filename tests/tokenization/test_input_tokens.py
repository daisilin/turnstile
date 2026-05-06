"""Verify that HF's canonical tokenizer produces the same input tokens as the fixtures.

This is the authoritative check that turnstile's Rust pipeline (minijinja + tokenizers
crate) matches the reference HuggingFace Python implementation.
"""

import json

import pytest

from conftest import FIXTURES_DIR, MODEL_CONFIGS, alias_for_model, get_processor
from transforms import normalize_tools_for_template, prepare_messages_for_template


def test_input_tokens_match_fixture(case_name: str, request_name: str) -> None:
    case_dir = FIXTURES_DIR / case_name
    fixture = json.loads((case_dir / f"{request_name}.json").read_text())
    request = fixture["request"]
    alias = alias_for_model(request["model"])
    hf_id = MODEL_CONFIGS[alias]

    messages = request["messages"]
    tools = request.get("tools")

    messages = prepare_messages_for_template(messages)
    if tools:
        tools = normalize_tools_for_template(tools)

    processor = get_processor(hf_id)

    rendered = processor.apply_chat_template(
        messages,
        tools=tools if tools else None,
        add_generation_prompt=True,
        tokenize=False,
    )

    token_ids = processor.encode(rendered, add_special_tokens=False)

    expected = fixture["input_tokens"]

    if token_ids != expected:
        first_diff = next(
            (i for i, (a, b) in enumerate(zip(expected, token_ids)) if a != b),
            min(len(expected), len(token_ids)),
        )
        pytest.fail(
            f"Token mismatch for {case_name}/{alias}:\n"
            f"  Expected {len(expected)} tokens, got {len(token_ids)}\n"
            f"  First divergence at index {first_diff}\n"
            f"  Expected[{first_diff}:{first_diff+5}]: {expected[first_diff:first_diff+5]}\n"
            f"  Actual  [{first_diff}:{first_diff+5}]: {token_ids[first_diff:first_diff+5]}"
        )
