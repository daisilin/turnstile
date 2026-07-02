"""Verify fixture output tokens parse to the same chat response as sglang.

The fixtures store the mocked sglang `/generate` token output. This test decodes
those output tokens, passes the text through sglang's real chat response parser,
and compares that normalized chat response to Turnstile's fixture response.
"""

import copy
import json
from types import SimpleNamespace
from typing import Any

import pytest

from conftest import FIXTURES_DIR, MODEL_CONFIGS, alias_for_model, get_processor
from sglang_import_shim import SglangChatApi, load_sglang_chat_api

SGLANG_TOOL_CALL_PARSERS: dict[str, str] = {
    "qwen_sglang": "qwen",
    "glm45_sglang": "glm45",
}
# Keep this named because zero reasoning-token normalization below is valid
# only for the same reasoning parser setting used by SGLang's response builder.
SGLANG_REASONING_PARSER: str | None = None


def _new_sglang_serving_for_responses(
    sglang: SglangChatApi, tool_call_parser: str, reasoning_parser: str | None
) -> Any:
    serving = sglang.OpenAIServingChat.__new__(sglang.OpenAIServingChat)
    serving.tokenizer_manager = SimpleNamespace(
        server_args=SimpleNamespace(enable_cache_report=False),
    )
    # _build_chat_response only reads template_manager.force_reasoning when a
    # reasoning parser is configured. Keep it false so the oracle does not force
    # reasoning extraction while testing response-parser behavior.
    serving.template_manager = SimpleNamespace(force_reasoning=False)
    # Use SGLang's detector for the Turnstile response_parser under test. New
    # model parser PRs should only need to add one SGLANG_TOOL_CALL_PARSERS entry.
    serving.tool_call_parser = tool_call_parser
    # Match SGLang's default server_args.reasoning_parser=None. Thread this
    # value into normalization too so any reasoning-related fixture exceptions
    # are visibly tied to the exact SGLang serving configuration.
    serving.reasoning_parser = reasoning_parser
    return serving


def _response_parser_for_settings(settings: dict[str, Any]) -> str:
    return settings.get("response_parser", "qwen_permissive")


def _is_sglang_response_parser(settings: dict[str, Any]) -> bool:
    return _response_parser_for_settings(settings).endswith("_sglang")


def _tool_call_parser_for_settings(settings: dict[str, Any]) -> str:
    response_parser = _response_parser_for_settings(settings)
    if not response_parser.endswith("_sglang"):
        raise AssertionError(
            f"response_parser {response_parser!r} is not an SGLang parity parser"
        )
    try:
        return SGLANG_TOOL_CALL_PARSERS[response_parser]
    except KeyError as exc:
        supported = ", ".join(sorted(SGLANG_TOOL_CALL_PARSERS))
        raise AssertionError(
            f"unsupported SGLang response_parser {response_parser!r}; expected one of [{supported}]"
        ) from exc


def _sglang_text_from_output_tokens(fixture: dict[str, Any]) -> str:
    request = fixture["request"]
    alias = alias_for_model(request["model"])
    processor = get_processor(MODEL_CONFIGS[alias])
    return processor.decode(
        fixture["sglang_response"]["output_ids"],
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )


def _chat_response_from_sglang(case_name: str, request_name: str) -> dict[str, Any]:
    fixture = _load_fixture(case_name, request_name)
    settings = _load_fixture_settings(case_name)
    tool_call_parser = _tool_call_parser_for_settings(settings)

    sglang = load_sglang_chat_api()
    chat_request = sglang.ChatCompletionRequest(**fixture["request"])
    sglang_response = copy.deepcopy(fixture["sglang_response"])
    sglang_response["text"] = _sglang_text_from_output_tokens(fixture)
    sglang_response["meta_info"]["id"] = fixture["response"]["id"]

    serving = _new_sglang_serving_for_responses(
        sglang,
        tool_call_parser,
        SGLANG_REASONING_PARSER,
    )
    response = serving._build_chat_response(
        chat_request,
        [sglang_response],
        fixture["response"]["created"],
    )
    return response.model_dump(mode="json", exclude_none=True)


def _load_fixture_settings(case_name: str) -> dict[str, Any]:
    settings_path = FIXTURES_DIR / case_name / "settings.json"
    if not settings_path.exists():
        return {}
    return json.loads(settings_path.read_text())


def _load_fixture(case_name: str, request_name: str) -> dict[str, Any]:
    case_dir = FIXTURES_DIR / case_name
    return json.loads((case_dir / f"{request_name}.json").read_text())


def _discover_sglang_response_parser_requests() -> list[tuple[str, str]]:
    cases: list[tuple[str, str]] = []
    for case_dir in sorted(FIXTURES_DIR.iterdir()):
        if not case_dir.is_dir():
            continue
        settings = _load_fixture_settings(case_dir.name)
        if not _is_sglang_response_parser(settings):
            continue
        _tool_call_parser_for_settings(settings)
        for request_path in sorted(case_dir.glob("request_*.json")):
            if request_path.is_file():
                cases.append((case_dir.name, request_path.stem))
    return cases


def _normalize_response(
    response: dict[str, Any], reasoning_parser: str | None
) -> dict[str, Any]:
    """Keep the SGLang parity check focused on response-parser semantics.

    This only removes fields that Turnstile deliberately does not model in its
    non-streaming chat completion response. It must not hide parser output such
    as reasoning text, tool call names, tool call arguments, or finish reasons.
    The reasoning_parser argument must match the fake SGLang serving object.
    """
    normalized = copy.deepcopy(response)
    # SGLang server extensions are not part of Turnstile's fixture response
    # schema, so they are stripped before comparing oracle and fixture output.
    normalized.pop("metadata", None)
    normalized.pop("sglext", None)

    usage = normalized.get("usage") or {}
    # Cache accounting belongs to SGLang's serving layer. These fixtures compare
    # response parsing for mocked completion tokens, not prompt-cache behavior.
    usage.pop("prompt_tokens_details", None)
    # A zero reasoning token count is only representation noise when the SGLang
    # oracle was built with reasoning_parser=None. If a future fixture enables a
    # reasoning parser, even zero reasoning accounting should stay in the parity
    # comparison until Turnstile explicitly models the same behavior.
    if reasoning_parser is None and usage.get("reasoning_tokens") == 0:
        usage.pop("reasoning_tokens", None)

    for choice in normalized.get("choices", []):
        message = choice.get("message") or {}
        if reasoning_parser is None and "reasoning_content" in message:
            raise ValueError(
                "reasoning_content is parser output, not fixture noise. "
                "This SGLang oracle is configured with reasoning_parser=None; "
                "add a reasoning-parser fixture path instead of normalizing it away."
            )
        tool_calls = message.get("tool_calls")
        if tool_calls is None:
            continue
        if not isinstance(tool_calls, list):
            raise ValueError("message.tool_calls must be a list when present")

        for tool_call in tool_calls:
            # Tool call IDs are opaque response-builder values. Stabilize only
            # the generated ID while preserving call order, type, name, and args.
            tool_call["id"] = "<tool-call-id>"
            function = tool_call.get("function") or {}
            arguments = function.get("arguments")
            if isinstance(arguments, str):
                try:
                    # SGLang and Turnstile may serialize the same JSON arguments
                    # with different whitespace. Parse and re-dump so the parity
                    # test compares argument values, not JSON formatting.
                    function["arguments"] = json.dumps(
                        json.loads(arguments),
                        ensure_ascii=False,
                        separators=(",", ":"),
                    )
                except json.JSONDecodeError:
                    pass

    return normalized


def _fixture_responses(case_name: str, request_name: str) -> tuple[dict[str, Any], dict[str, Any]]:
    fixture = _load_fixture(case_name, request_name)
    sglang_response = _normalize_response(
        _chat_response_from_sglang(case_name, request_name),
        SGLANG_REASONING_PARSER,
    )
    turnstile_response = _normalize_response(fixture["response"], SGLANG_REASONING_PARSER)
    return sglang_response, turnstile_response


def _pretty(value: dict[str, Any]) -> str:
    return json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True)


SGLANG_RESPONSE_PARSER_REQUESTS = _discover_sglang_response_parser_requests()


@pytest.mark.parametrize(
    "sglang_case_name,sglang_request_name",
    SGLANG_RESPONSE_PARSER_REQUESTS,
    ids=[
        f"{case_name}-{request_name}"
        for case_name, request_name in SGLANG_RESPONSE_PARSER_REQUESTS
    ],
)
def test_response_matches_sglang(
    sglang_case_name: str, sglang_request_name: str
) -> None:
    sglang_response, turnstile_response = _fixture_responses(
        sglang_case_name,
        sglang_request_name,
    )
    assert sglang_response == turnstile_response, (
        f"Response mismatch for {sglang_case_name}/{sglang_request_name}\n"
        f"sglang:\n{_pretty(sglang_response)}\n"
        f"turnstile:\n{_pretty(turnstile_response)}"
    )
