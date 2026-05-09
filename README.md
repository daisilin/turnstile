<p align="center">
  <img src="logo.png" alt="Turnstile" width="300">
</p>

# Turnstile

**Token-level rollout capture for RL training of LLM agents — built to make [Strands](https://github.com/strands-agents/sdk-python) rollouts trainable.**

Turnstile is a proxy that sits between an agent orchestrator and an inference backend. To the orchestrator — a [Strands](https://github.com/strands-agents/sdk-python) agent, [OpenHands](https://github.com/All-Hands-AI/OpenHands), or anything else speaking OpenAI chat — it looks like a normal OpenAI Chat Completions API. To the trainer, it exposes the token sequences, response masks, and log-probabilities you actually need to update a model. It closes the gap between agent rollout frameworks and RL training frameworks without requiring either side to change.

- **Works with Strands out of the box.** Strands is Amazon's open-source agent SDK. Point its OpenAI model provider at Turnstile and every rollout is captured as RL-ready training data — no Strands fork, no orchestrator-specific integration.
- **Drop-in proxy.** Other orchestrators work too: anything that speaks the OpenAI Chat Completions API is supported, no SDK changes or special clients.
- **Token-level capture.** Records exact prompt/output token IDs and per-token logprobs straight from the backend, so training sees the same tokens the model saw.
- **Prefix-aware sequence collapsing.** Multi-turn agent loops — exactly the shape Strands produces — collapse into one contiguous sequence with a trainable mask instead of N redundant copies of the history.
- **Generic training schema.** Exports `(tokens, mask, logprobs)`. Framework-specific conversion (SLIME, etc.) lives in client-side adapters, not in the proxy.
- **Pluggable frontend and backend.** OpenAI Chat Completions on the front, sglang on the back today — both interfaces are designed to grow.
- **Embeddable.** Run as a standalone server, or drop it into a Python training script via PyO3 bindings and get in-process access to training data.

## Problem

RL training for LLM agents splits into two phases handled by different systems:

1. **Rollout** — an agent attempts a task. Orchestrators like [Strands](https://github.com/strands-agents/sdk-python) (Amazon's open-source agent SDK) and [OpenHands](https://github.com/All-Hands-AI/OpenHands) drive this through an OpenAI-compatible chat API.
2. **Training** — a model is updated on what happened. Frameworks like [SLIME](https://github.com/huggingface/slime) need token sequences, masks distinguishing model output from environment input, and log-probabilities.

The orchestrator talks to a black-box chat API. The trainer needs the stuff that black box hides. A Strands agent doesn't know — or need to know — the exact tokens its model saw, but the trainer can't update weights without them. Teams end up writing custom adapters, forking orchestrators, or piping brittle log scraping into training — and nobody owns the gap. Turnstile owns it, so Strands doesn't have to change to be trainable.

## What Turnstile does

Turnstile sits in the middle. The orchestrator thinks it's talking to a normal OpenAI API. Turnstile forwards requests to the real inference backend (sglang today, vLLM and others over time), streams responses back, and silently records every token in and out along with its logprob.

```mermaid
flowchart LR
    Orchestrator["Orchestrator\n(Strands, OpenHands)"]
    Turnstile["Turnstile\n(proxy)"]
    Engine["Inference Engine\n(sglang, vllm)"]
    Data["Training-ready\nsequences + masks"]
    Training["RL Training\n(SLIME, etc.)"]

    Orchestrator -- "OpenAI API" --> Turnstile
    Turnstile -- "stream response" --> Orchestrator
    Turnstile -- "Backend API" --> Engine
    Engine -- "stream response" --> Turnstile
    Turnstile -- "episode complete" --> Data
    Data --> Training
```

When the rollout finishes, the training loop asks Turnstile for the episode's data and gets back training-ready sequences grouped by `group_id` (an arbitrary user-chosen tag for a rollout or experiment).

## Quickstart

Install the Python bindings from CodeArtifact:

```bash
aws codeartifact login --tool pip --domain turnstile --repository python --region us-east-1
pip install turnstile
```

Embed Turnstile inside a training script and route a Strands agent through it:

```python
import turnstile
from openai import OpenAI

with turnstile.Proxy(
    backend_url="http://localhost:30000",        # your sglang server
    model="Qwen/Qwen2.5-0.5B-Instruct",
) as proxy:
    # Point a Strands agent (or any OpenAI-compatible orchestrator) at proxy.addr.
    # group_id is supplied via the URL path: /group/<id>/v1/...
    client = OpenAI(base_url=f"http://{proxy.addr}/group/episode-42/v1", api_key="-")

    # ... run a Strands rollout against `client`; Turnstile captures every turn ...
    client.chat.completions.create(
        model="Qwen/Qwen2.5-0.5B-Instruct",
        messages=[{"role": "user", "content": "Plan a trip to Paris."}],
    )

    # At the end of the episode, pull training data in-process.
    for seq in proxy.get_training_sequences("episode-42"):
        tokens   = seq.tokens     # list[int]
        mask     = seq.mask       # list[bool]  — True where the model generated
        logprobs = seq.logprobs   # list[float] — 0.0 at input positions
        versions = seq.weight_versions  # list[tuple[int, str]]
```

Strands ships an OpenAI model provider, so wiring an agent to Turnstile is a base-URL change and nothing else — the agent code is unchanged between an unmonitored run and a training run.

Prefer a standalone server? Run `turnstile` as a service and talk to it over HTTP with the `turnstile` Python client, or any HTTP client — the API is just `GET /group/{id}/v1/training/sequences`.

## Sequence construction

Turnstile handles the two shapes agent rollouts actually take:

**Prefix-overlapping turns (the default shape Strands produces).** Each turn's prompt is the full conversation history plus new environment tokens, so turn N+1's input is a suffix extension of turn N's full sequence. Turnstile detects the overlap and collapses every turn into one contiguous sequence with a trainable mask:

```
tokens: [sys] [usr] [ast] [ast] [ast] [env] [env] [ast] [ast] [ast] [env] [ast] [ast] ...
mask:    0     0     1     1     1     0     0     1     1     1     0     1     1   ...
```

`1` = model-generated (trainable), `0` = environment/user input (masked). This eliminates the N redundant copies of the conversation prefix you'd get from recording each turn independently, and produces exactly the shape an RL trainer expects.

**Non-overlapping turns.** When turns don't share a prefix — independent requests within an episode, or an orchestrator that rewrites context between turns — collapsing isn't possible. Turnstile returns multiple independent sequences per episode, each with its own mask, and the trainer treats them as separate examples.

## Training data schema

One schema for every backend and every trainer:

- **`tokens`** — the full collapsed token sequence for the episode (or sequence segment).
- **`mask`** — boolean per-token mask; `true` means model-generated (trainable).
- **`logprobs`** — per-token log-probabilities; `0.0` at input positions, actual backend values at generated positions.
- **`weight_versions`** — token offsets where SGLang reported a new backend weight version for the turn, e.g. `[[0, "default"], [41, "2"]]`.
- **`routed_experts`** — optional base64-encoded SGLang MoE routing payload for R3 routing replay. Enable it with `TURNSTILE_RETURN_ROUTED_EXPERTS=true` or `turnstile.Proxy(..., return_routed_experts=True)`. Downstream training decodes it as int32 expert IDs and reshapes it with the model's `(num_layers, top_k)`.

Framework-specific conversion (e.g. SLIME's expected layout) lives in client-side adapters, not in the proxy. The proxy stays small and generic.

### Manual R3 MoE smoke test

R3 capture is disabled by default and is not part of CI. To verify it locally against a real MoE model, start SGLang with routing support, start Turnstile with routing capture enabled, then run the ignored e2e test.

The CPU-only Xeon image currently needs the in-container `pin_memory=False` patch below because SGLang's routed-expert capturer otherwise tries to allocate pinned host memory, which requires an accelerator backend. GPU deployments should not need that patch.

```bash
docker run --rm --name turnstile-r3-sglang \
  -p 30000:30000 \
  -v sglang-hf-cache:/root/.cache/huggingface \
  --entrypoint /bin/bash \
  lmsysorg/sglang:v0.5.10.post1-xeon \
  -lc "/opt/.venv/bin/python - <<'PY'
from pathlib import Path
p = Path('/opt/.venv/lib/python3.12/site-packages/sglang/srt/layers/moe/routed_experts_capturer.py')
p.write_text(p.read_text().replace('pin_memory=True,', 'pin_memory=False,'))
PY
/opt/.venv/bin/python -m sglang.launch_server \
    --model-path Qwen/Qwen1.5-MoE-A2.7B-Chat \
    --host 0.0.0.0 \
    --port 30000 \
    --disable-overlap-schedule \
    --enable-return-routed-experts \
    --max-total-tokens 4096"

MODEL_NAME=Qwen/Qwen1.5-MoE-A2.7B-Chat \
BACKEND_URL=http://localhost:30000 \
TURNSTILE_RETURN_ROUTED_EXPERTS=true \
TURNSTILE_LISTEN_ADDR=0.0.0.0:8082 \
cargo run -p turnstile-core

TURNSTILE_RETURN_ROUTED_EXPERTS=true \
MODEL_NAME=Qwen/Qwen1.5-MoE-A2.7B-Chat \
TURNSTILE_URL=http://localhost:8082 \
cargo test --manifest-path tests/e2e/Cargo.toml --test r3_moe -- --ignored --nocapture
```

## Architecture

Three components, intentionally small:

- **Core proxy (Rust).** Async Axum server. Handles request forwarding, response streaming, token recording, sequence collapsing, and group-scoped storage. Loads the tokenizer and HuggingFace chat template directly so that what the trainer sees matches what the model saw.
- **Python bindings (PyO3).** Wrap the Rust core. Start/stop the proxy from a training script, read training data in-process — no extra HTTP hop when you're co-located.
- **Python client library.** Standalone HTTP client for remote Turnstile instances, plus adapters that convert the generic schema into framework-specific formats (SLIME first; more to follow).

The API surface is modular on purpose. The OpenAI Chat Completions frontend is exactly what Strands (and most other orchestrators) speak, but the recording and collapsing logic is independent of any one API shape. The inference backend interface operates at the token level (token-in, token-out), so adding vLLM or another token-level engine doesn't touch capture or collapsing.

## Ecosystem

Designed to compose with what people are already using:

| Layer              | Works with today           | Designed to add |
| ------------------ | -------------------------- | --------------- |
| Orchestrator       | **[Strands](https://github.com/strands-agents/sdk-python)** (primary target), [OpenHands](https://github.com/All-Hands-AI/OpenHands), anything using the OpenAI Chat Completions API | — |
| Inference backend  | sglang                     | vLLM, other token-level engines |
| Training framework | SLIME (via client adapter) | Additional adapters live in the client library |

The primary target is Strands: Turnstile exists so that rollouts produced by Strands agents are immediately usable for RL training, with no fork and no orchestrator-side integration code.

## What Turnstile is not

To keep the scope honest:

- Not a model, dataset, or set of weights.
- Not an RL algorithm or training recipe — it captures rollouts, it doesn't prescribe how you train on them.
- Not a replacement for Strands, OpenHands, sglang, vLLM, or SLIME.
- Not a managed or production service.

## Status

Early development. APIs, schemas, and backend support will move. Feedback and integrations are welcome.
