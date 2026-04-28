# Turnstile

A proxy server that captures token-level data from LLM rollouts for RL training.

## Problem

In RL training for LLM agents, there are two distinct phases: **rollout** (the agent does a task) and **training** (you update weights based on what happened). The ecosystem has good tools for each phase independently — orchestrators like [OpenHands](https://github.com/All-Hands-AI/OpenHands) and [Strands](https://github.com/strands-agents/sdk-python) handle rollouts, and training frameworks like [SLIME](https://github.com/huggingface/slime) handle weight updates — but bridging the two is awkward.

The orchestrator talks to a black-box OpenAI-compatible API. The training framework needs token-level sequences with masks that distinguish model output (trainable) from environment input (not trainable). Nobody owns the gap.

## What Turnstile does

Turnstile sits between the orchestrator and the inference engine. The orchestrator thinks it's talking to a normal OpenAI API. Turnstile forwards requests to the actual inference backend (sglang, vllm, etc.), streams responses back, and silently records every token in and out.

```
┌─────────────┐      OpenAI API      ┌───────────┐      Backend API      ┌─────────────────┐
│ Orchestrator │ ──────────────────▶  │ Turnstile │ ──────────────────▶  │ Inference Engine │
│ (Strands,    │ ◀──────────────────  │  (proxy)  │ ◀──────────────────  │ (sglang, vllm)   │
│  OpenHands)  │    stream response   │           │    stream response   │                   │
└─────────────┘                       └─────┬─────┘                      └─────────────────┘
                                            │
                                            │ episode complete
                                            ▼
                                    ┌───────────────┐
                                    │ Training-ready │
                                    │   sequences    │
                                    │   + masks      │
                                    └───────┬───────┘
                                            │
                                            ▼
                                    ┌───────────────┐
                                    │  RL Training   │
                                    │  (SLIME, etc.) │
                                    └───────────────┘
```

When the RL loop finishes a rollout, it queries Turnstile for training data. Turnstile returns the full token sequence for the episode along with a mask indicating which tokens are model-generated (and therefore trainable).

### Multi-turn prefix collapsing

The hard part. In a multi-turn agentic interaction, each turn's prompt is the full conversation history plus new environment tokens. Naively, you'd get N redundant copies of the conversation prefix.

Turnstile recognizes that turn N+1's input is a suffix extension of turn N's full sequence. It collapses all turns into a single contiguous token sequence and emits a training mask like:

```
tokens: [sys] [usr] [ast] [ast] [ast] [env] [env] [ast] [ast] [ast] [env] [ast] [ast] ...
mask:    0     0     1     1     1     0     0     1     1     1     0     1     1   ...
```

Where `1` = model-generated (trainable) and `0` = environment/user input (masked out during training). This gives the training framework exactly what it needs without redundant data.

## Architecture

**Core proxy (Rust):** High-performance async proxy server. Handles request forwarding, response streaming, token recording, and sequence collapsing.

**Python bindings:** Wraps the Rust core for use from Python training scripts. Start/stop the proxy, configure it, and retrieve training data programmatically.

**Python client library:** Standalone client for querying Turnstile for training data and converting it to framework-specific formats. Training framework adapters (e.g., SLIME) live here.

### Modularity

The API surface is modular. Turnstile ships with an OpenAI Chat Completions frontend (the minimum Strands and most orchestrators need), but the design supports adding other API frontends without changing the core recording and collapsing logic.

Similarly, the inference backend interface is pluggable — the initial implementation forwards to any OpenAI-compatible server, but alternative backends can be added.

## Training data schema

Turnstile returns a generic schema. Framework-specific conversion (e.g., to SLIME's expected format) is handled by adapters in the client library, not in the proxy itself.

An episode's training data contains:

- **`token_ids`**: The full collapsed token sequence for the episode.
- **`mask`**: A boolean mask over `token_ids`. `true` for model-generated tokens (trainable), `false` for environment/prompt tokens.
- **`turn_boundaries`**: Indices marking where each turn begins and ends, for frameworks that need turn-level granularity.
- **`metadata`**: Per-episode metadata (task ID, reward, timing, token counts, etc.).

## Status

Early development.
