#!/usr/bin/env python3
"""Build a feigned tokenization fixture for any SGLang response-parser model.

Some response-parser edge cases (malformed/truncated tool calls, multiple calls
in one turn, unknown tools, tool_choice=none gating, etc.) are awkward to elicit
from a live model on demand. For those we hand-author the assistant output text
exactly as SGLang would have decoded it, tokenize it with the model's *real* HF
tokenizer to obtain `output_ids`, and synthesize the `meta_info` SGLang returns.

The authoritative `response` is produced afterwards by
`regenerate_sglang_responses.py`; `training.json` plus the Turnstile `response`
are filled by `cargo run --example finalize_feigned_case` and validated by the
Rust `tokenization_fixtures` test. This script only fills `input_tokens`,
`sglang_response`, and a placeholder `response`.

Model-agnostic: the tokenizer is loaded from the fixture's `request.model`, so
the same tool works for GLM, Qwen, MiniMax, etc. The `--stop-token` must be the
model's stop/eos id (e.g. GLM `<|endoftext|>`=151329, Qwen `<|im_end|>`=151645).

Gotchas handled:
- `input_tokens` come from Turnstile's own renderer (the render_case_input
  example), so they match what Turnstile would actually send.
- Output text is tokenized with add_special_tokens=False so the prompt's BOS /
  template prefix is never re-injected into the output.
- The stop token is appended as an integer id (never literal text), so
  decode(output_ids, skip_special_tokens=True) reproduces exactly the authored
  text (round-trip is asserted). This only works for models whose tool-call
  markers are ordinary text tokens (GLM/Qwen/MiniMax); models with special-token
  markers (DeepSeek/Kimi/gpt-oss) can't use this path.
- For length finishes (truncated output) no stop token is appended and the
  finish_reason is {"type":"length"}.
"""

import argparse
import json
import subprocess
from pathlib import Path

from transformers import AutoTokenizer

FIXTURE_CREATED = 1_700_000_000

FIXTURES_DIR = (
    Path(__file__).resolve().parent.parent.parent
    / "crates"
    / "turnstile-core"
    / "tests"
    / "fixtures"
    / "tokenization"
)
RENDER_BIN = (
    Path(__file__).resolve().parent.parent.parent
    / "target"
    / "debug"
    / "examples"
    / "render_case_input"
)

_tok_cache: dict[str, object] = {}


def tokenizer(model: str):
    if model not in _tok_cache:
        _tok_cache[model] = AutoTokenizer.from_pretrained(model, trust_remote_code=True)
    return _tok_cache[model]


def render_input_tokens(request_path: Path) -> list[int]:
    out = subprocess.run(
        [str(RENDER_BIN), str(request_path)],
        check=True,
        capture_output=True,
        text=True,
    )
    data = json.loads(out.stdout)
    input_tokens = data["input_tokens"]
    assert input_tokens, "render produced no input tokens"
    return input_tokens


def build_output(
    model: str, text: str, finish: str, stop_token: int
) -> tuple[list[int], dict]:
    tok = tokenizer(model)
    output_ids = tok.encode(text, add_special_tokens=False)
    if finish == "stop":
        output_ids = output_ids + [stop_token]
    # Round-trip guard: decode(skip_special_tokens=True) must reproduce the text.
    decoded = tok.decode(output_ids, skip_special_tokens=True)
    assert decoded == text, (
        "retokenization drift (this model's tool markers may be special tokens "
        "that do not round-trip; feigned fixtures are unsupported for it):\n"
        f"  want: {text!r}\n"
        f"  got : {decoded!r}"
    )
    if finish == "stop":
        finish_reason = {"type": "stop", "matched": stop_token}
    else:
        finish_reason = {"type": "length", "length": len(output_ids)}
    return output_ids, finish_reason


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", required=True)
    parser.add_argument(
        "--request",
        default="request_1",
        help="which request_N file in the case to fill (default request_1)",
    )
    parser.add_argument(
        "--text",
        required=True,
        help="assistant output text exactly as SGLang would decode it",
    )
    parser.add_argument("--finish", choices=["stop", "length"], default="stop")
    parser.add_argument(
        "--stop-token",
        type=int,
        required=True,
        help="the model's stop/eos token id, appended for stop finishes "
        "(GLM <|endoftext|>=151329, Qwen <|im_end|>=151645)",
    )
    args = parser.parse_args()

    case_dir = FIXTURES_DIR / args.case
    request_path = case_dir / f"{args.request}.json"
    assert request_path.is_file(), f"missing {request_path}"

    fixture = json.loads(request_path.read_text())
    request = fixture["request"]

    input_tokens = render_input_tokens(request_path)
    output_ids, finish_reason = build_output(
        request["model"], args.text, args.finish, args.stop_token
    )

    logprobs = [[-0.1, tid, None] for tid in output_ids]
    fixture["input_tokens"] = input_tokens
    fixture["sglang_response"] = {
        "text": args.text,
        "output_ids": output_ids,
        "meta_info": {
            "id": f"feigned-{args.case}-{args.request}",
            "finish_reason": finish_reason,
            "prompt_tokens": len(input_tokens),
            "completion_tokens": len(output_ids),
            "cached_tokens": 0,
            "weight_version": "default",
            "output_token_logprobs": logprobs,
        },
    }
    # Placeholder; regenerate_sglang_responses.py overwrites this with the
    # authoritative SGLang parse for the case's response_parser.
    fixture.setdefault("response", {})

    request_path.write_text(json.dumps(fixture, indent=2) + "\n")
    print(
        f"[{args.case}/{args.request}] input={len(input_tokens)} "
        f"output={len(output_ids)} finish={finish_reason['type']}"
    )


if __name__ == "__main__":
    main()
