<p align="center">
  <img src="logo.png" alt="Turnstile" width="300">
</p>

# Turnstile

A proxy server that captures token-level data from LLM rollouts for RL training.

## Problem

In RL training for LLM agents, there are two distinct phases: **rollout** (the agent does a task) and **training** (you update weights based on what happened). The ecosystem has good tools for each phase independently — orchestrators like [OpenHands](https://github.com/All-Hands-AI/OpenHands) and [Strands](https://github.com/strands-agents/sdk-python) handle rollouts, and training frameworks like [SLIME](https://github.com/huggingface/slime) handle weight updates — but bridging the two is awkward.

The orchestrator talks to a black-box OpenAI-compatible API. The training framework needs token-level sequences with masks that distinguish model output (trainable) from environment input (not trainable). Nobody owns the gap.

## What Turnstile does

Turnstile sits between the orchestrator and the inference engine. The orchestrator thinks it's talking to a normal OpenAI API. Turnstile forwards requests to the actual inference backend (sglang, vllm, etc.), streams responses back, and silently records every token in and out.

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

When the RL loop finishes a rollout, it queries Turnstile for training data. Turnstile returns the full token sequence for the episode along with a mask indicating which tokens are model-generated (and therefore trainable).

### Sequence construction

Turnstile handles two cases depending on how turns relate to each other:

**Prefix-overlapping turns (common in agentic loops).** Each turn's prompt is the full conversation history plus new environment tokens, so turn N+1's input is a suffix extension of turn N's full sequence. Turnstile detects this overlap and collapses all turns into a single contiguous token sequence with a training mask:

```
tokens: [sys] [usr] [ast] [ast] [ast] [env] [env] [ast] [ast] [ast] [env] [ast] [ast] ...
mask:    0     0     1     1     1     0     0     1     1     1     0     1     1   ...
```

Where `1` = model-generated (trainable) and `0` = environment/user input (masked out during training). This eliminates the N redundant copies of the conversation prefix you'd get from recording each turn independently.

**Non-overlapping turns.** When turns don't share a prefix (e.g., independent requests within the same episode, or an orchestrator that rebuilds context differently between turns), collapsing isn't possible. Turnstile returns multiple separate sequences for the episode, each with its own mask. The training framework can handle these as independent training examples.

## Architecture

**Core proxy (Rust):** High-performance async proxy server. Handles request forwarding, response streaming, token recording, and sequence collapsing.

**Python bindings:** Wraps the Rust core for use from Python training scripts. Start/stop the proxy, configure it, and retrieve training data programmatically.

**Python client library:** Standalone client for querying Turnstile for training data and converting it to framework-specific formats. Training framework adapters (e.g., SLIME) live here.

### Modularity

The API surface is modular. Turnstile ships with an OpenAI Chat Completions frontend (the minimum Strands and most orchestrators need), but the design supports adding other API frontends without changing the core recording and collapsing logic.

Similarly, the inference backend interface is pluggable — the backend always operates at the token level (token in, token out). The initial implementation targets sglang, but adding support for vllm or other engines should be straightforward.

## Training data schema

Turnstile returns a generic schema. Framework-specific conversion (e.g., to SLIME's expected format) is handled by adapters in the client library, not in the proxy itself.

An episode's training data contains:

- **`token_ids`**: The full collapsed token sequence for the episode.
- **`mask`**: A boolean mask over `token_ids`. `true` for model-generated tokens (trainable), `false` for environment/prompt tokens.
- **`turn_boundaries`**: Indices marking where each turn begins and ends, for frameworks that need turn-level granularity.
- **`metadata`**: Per-episode metadata (task ID, reward, timing, token counts, etc.).

## Status

Early development.
