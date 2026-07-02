"""Regenerate SGLang-compatible fixture responses from SGLang's response builder."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from conftest import FIXTURES_DIR, MODEL_CONFIGS, alias_for_model, get_processor
from sglang_import_shim import SglangChatApi, load_sglang_chat_api


FIXTURE_CREATED = 1_700_000_000
SGLANG_TOOL_CALL_PARSERS = {
    "qwen_sglang": "qwen",
    "glm45_sglang": "glm45",
}
# Keep this named because zero reasoning-token normalization below is valid
# only for the same reasoning parser setting used by SGLang's response builder.
SGLANG_REASONING_PARSER: str | None = None


def _load_settings(case_dir: Path) -> dict[str, Any]:
    settings_path = case_dir / "settings.json"
    if not settings_path.exists():
        return {}
    return json.loads(settings_path.read_text())


def _request_paths(case_dir: Path) -> list[Path]:
    return sorted(case_dir.glob("request_*.json"))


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


def _decoded_output_text(fixture: dict[str, Any]) -> str:
    request = fixture["request"]
    alias = alias_for_model(request["model"])
    processor = get_processor(MODEL_CONFIGS[alias])
    return processor.decode(
        fixture["sglang_response"]["output_ids"],
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )


def _normalize_response_for_fixture(
    response: dict[str, Any], reasoning_parser: str | None
) -> dict[str, Any]:
    """Keep the SGLang oracle fixture focused on response-parser semantics.

    This only removes fields that Turnstile deliberately does not model in its
    non-streaming chat completion response. It must not hide parser output such
    as reasoning text, tool call names, tool call arguments, or finish reasons.
    The reasoning_parser argument must match the fake SGLang serving object.
    """
    normalized = copy.deepcopy(response)
    # SGLang server extensions are not part of Turnstile's fixture response
    # schema, so they are stripped before writing the oracle response.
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
        for index, tool_call in enumerate(tool_calls):
            # Tool call IDs are opaque response-builder values. Stabilize only
            # the generated ID while preserving call order, type, name, and args.
            tool_call["id"] = f"call_{index:032x}"
            function = tool_call.get("function") or {}
            arguments = function.get("arguments")
            if isinstance(arguments, str):
                # SGLang and Turnstile may serialize the same JSON arguments
                # with different whitespace. Parse and re-dump so the fixture
                # compares argument values, not JSON formatting.
                function["arguments"] = json.dumps(
                    json.loads(arguments),
                    ensure_ascii=False,
                    separators=(",", ":"),
                )

    return normalized


def _response_from_sglang(
    sglang: SglangChatApi,
    serving: Any,
    case_name: str,
    request_path: Path,
    fixture: dict[str, Any],
) -> dict[str, Any]:
    request_number = int(request_path.stem.removeprefix("request_"))
    chat_request = sglang.ChatCompletionRequest(**fixture["request"])
    sglang_response = copy.deepcopy(fixture["sglang_response"])
    sglang_response["text"] = _decoded_output_text(fixture)
    sglang_response["meta_info"]["id"] = f"turnstile-fixture-{case_name}-{request_number}"

    response = serving._build_chat_response(
        chat_request,
        [sglang_response],
        FIXTURE_CREATED,
    )
    return _normalize_response_for_fixture(
        response.model_dump(mode="json", exclude_none=True),
        SGLANG_REASONING_PARSER,
    )


def regenerate_case(case_name: str) -> None:
    case_dir = FIXTURES_DIR / case_name
    if not case_dir.is_dir():
        raise SystemExit(f"fixture case {case_name!r} was not found in {FIXTURES_DIR}")
    settings = _load_settings(case_dir)
    response_parser = settings.get("response_parser")
    tool_call_parser = SGLANG_TOOL_CALL_PARSERS.get(response_parser)
    if tool_call_parser is None:
        supported = ", ".join(sorted(SGLANG_TOOL_CALL_PARSERS))
        raise SystemExit(
            f"{case_name}/settings.json must set response_parser to one of: {supported}"
        )

    sglang = load_sglang_chat_api()
    serving = _new_sglang_serving_for_responses(
        sglang,
        tool_call_parser,
        SGLANG_REASONING_PARSER,
    )
    for request_path in _request_paths(case_dir):
        fixture = json.loads(request_path.read_text())
        fixture["response"] = _response_from_sglang(
            sglang,
            serving,
            case_name,
            request_path,
            fixture,
        )
        request_path.write_text(json.dumps(fixture, ensure_ascii=False, indent=2) + "\n")
        print(f"[{case_name}/{request_path.stem}] wrote SGLang oracle response")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", required=True)
    args = parser.parse_args()
    regenerate_case(args.case)


if __name__ == "__main__":
    main()
