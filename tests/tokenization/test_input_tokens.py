"""Verify that fixture input tokens decode to HF's canonical prompt text.

This checks that turnstile's Rust pipeline (minijinja + tokenizers crate)
matches the reference HuggingFace Python implementation in string-space.
Equivalent prompt text can have different token segmentations, so this test
does not require the HF tokenizer to reproduce the exact fixture token IDs.
"""

import json

import pytest

from conftest import FIXTURES_DIR, MODEL_CONFIGS, alias_for_model, get_processor
from transforms import normalize_tools_for_template, prepare_messages_for_template


PROMPT_TEXT_BLACKLIST: dict[tuple[str, str], str] = {
    # Stateful replay: this follow-up intentionally preserves the assistant
    # response with both raw malformed content and structured parse_failure
    # tool_calls. HF's stateless template re-renders the structured tool call,
    # while Turnstile resumes from the original output tokens.
    (
        "malformed_tool_call_invalid_escape_followup",
        "request_2",
    ): "stateful parse_failure replay renders differently in HF",
    # Stateful replay: the client echoes assistant content that already contains
    # the generated <tool_call> XML plus structured tool_calls for the same call.
    # HF's stateless template renders both representations, while Turnstile
    # replays the original assistant output tokens and appends only the suffix.
    (
        "tool_call_content_and_tool_calls_duplication",
        "request_2",
    ): "stateful assistant replay avoids duplicate structured tool_call rendering",
}


def _render_and_compare(case_name: str, request_name: str) -> str | None:
    """Render fixture via HF and compare to decoded input_tokens.

    Returns None if they match, or an error message describing the mismatch.
    """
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

    expected = processor.decode(
        fixture["input_tokens"],
        skip_special_tokens=False,
        clean_up_tokenization_spaces=False,
    )

    if rendered != expected:
        first_diff = next(
            (i for i, (a, b) in enumerate(zip(expected, rendered)) if a != b),
            min(len(expected), len(rendered)),
        )
        return (
            f"Prompt text mismatch for {case_name}/{alias}:\n"
            f"  Expected {len(expected)} chars, got {len(rendered)}\n"
            f"  First divergence at char {first_diff}\n"
            f"  Expected[{first_diff}:{first_diff+40}]: "
            f"{expected[first_diff:first_diff+40]!r}\n"
            f"  Actual  [{first_diff}:{first_diff+40}]: "
            f"{rendered[first_diff:first_diff+40]!r}"
        )
    return None


def test_input_prompt_text_matches_fixture(case_name: str, request_name: str) -> None:
    if reason := PROMPT_TEXT_BLACKLIST.get((case_name, request_name)):
        pytest.skip(reason)

    if error := _render_and_compare(case_name, request_name):
        pytest.fail(error)


def test_blacklisted_fixtures_actually_fail() -> None:
    """Ensure every blacklisted fixture genuinely mismatches HF rendering.

    If a blacklisted case starts passing, the blacklist entry is stale and
    should be removed.
    """
    for (case_name, request_name), reason in PROMPT_TEXT_BLACKLIST.items():
        error = _render_and_compare(case_name, request_name)
        assert error is not None, (
            f"Blacklisted fixture {case_name}/{request_name} now passes "
            f"(reason: {reason!r}). Remove it from PROMPT_TEXT_BLACKLIST."
        )
