# OpenHands → Turnstile → SLIME integration

This walkthrough shows an end-to-end RL training loop that uses Turnstile to
capture multi-turn agent rollouts and feed them to
[SLIME](https://github.com/THUDM/slime) for GRPO training, with **no changes to
the agent harness**. The agent runs on
[OpenHands](https://github.com/All-Hands-AI/OpenHands) as an ordinary
OpenAI-compatible client; Turnstile sits in front of the SGLang backend and
exports token-native training sequences; a thin client-side adapter
(`turnstile.adapters.slime`) converts those sequences into SLIME samples.

It also documents one non-obvious correctness pitfall — GRPO advantage grouping
under multi-turn fan-out — and how the adapter is designed to avoid it.

## Topology

```
OpenHands agent (unmodified, OpenAI Chat Completions client)
        │  base_url = http://{proxy}/group/{group_id}/v1
        ▼
Turnstile proxy  ──────────────►  SGLang backend
        │  get_training_sequences(group_id) -> list[TrainingSequence]
        ▼
turnstile.adapters.slime.fan_out_rollout(...)  -> list[SlimeTrainingRecord]
        │  copy fields onto slime.utils.types.Sample
        ▼
SLIME trainer (Megatron + GRPO)
```

The only integration touch-point for the agent is the base URL. The same
OpenHands code runs unmonitored or under training; Turnstile captures every turn
at the proxy boundary.

## Why the adapter fans out one sample per turn

A multi-turn agent rollout issues one chat-completions call per turn. Turnstile
merges consecutive calls into a single `TrainingSequence` when their tokens line
up as a clean prefix extension, but a re-rendered tool turn (new chat-template
markers, observation text) shifts token boundaries and forces a **new**
sequence. So one rollout returns a *list* of `TrainingSequence` "fragments",
each an independent `[input tokens][assistant tokens]` span.

The agent's reward reflects the *whole* trajectory, so training must put
gradient on **every** fragment's assistant tokens. An adapter that keeps only
the longest fragment silently trains on a fraction of the agent's actions.
`fan_out_rollout` emits one `SlimeTrainingRecord` per fragment, all sharing the
rollout's reward:

```python
import turnstile
from openai import OpenAI
from turnstile.adapters.slime import fan_out_rollout

with turnstile.Proxy(backend_url="http://localhost:30000", model=MODEL) as proxy:
    group_id = proxy.create_group(max_trajectory_tokens=8192)
    client = OpenAI(base_url=f"http://{proxy.addr}/group/{group_id}/v1", api_key="-")

    # ... drive OpenHands against `client` until the task terminates ...
    reward = score_with_pytest(workspace)          # your environment's reward

    sequences = proxy.get_training_sequences(group_id)
    records = fan_out_rollout(sequences, rollout_id=group_id, skip_empty=True)

    samples = []
    for rec in records:
        s = Sample(prompt=prompt, label=label)     # slime.utils.types.Sample
        s.tokens = rec.tokens
        s.response_length = rec.response_length
        s.loss_mask = rec.loss_mask                # length == response_length
        s.rollout_log_probs = rec.rollout_log_probs
        s.reward = reward                          # shared across the rollout
        s.metadata = {"rollout_id": rec.rollout_id,
                      "fragment_index": rec.fragment_index}
        samples.append(s)
    return samples          # slime accepts list[Sample] from a custom generate fn
```

Each `SlimeTrainingRecord` guarantees `len(loss_mask) == response_length ==
len(rollout_log_probs)` and `prompt_len + response_length == len(tokens)` —
exactly the invariants SLIME asserts when ingesting a `Sample`. A `0.0` logprob
at an assistant position is a real value (top-1 under deterministic sampling),
not missing data, and is preserved.

## Pitfall: GRPO advantage grouping under fan-out

GRPO normalizes advantages *within each prompt's group* of
`n_samples_per_prompt` rollouts. SLIME's default reward post-processing does this
by reshaping the flat reward list to `(-1, n_samples_per_prompt)`. That reshape
assumes **a fixed number of samples per prompt**.

Fan-out breaks that assumption: each rollout produces a *variable* number of
fragment-samples, so the flattened batch length is `Σ fragment_counts`, which
almost never equals `n_samples_per_prompt * rollout_batch_size`. When the
reshape's length check fails, the trainer can silently fall back to treating the
**entire batch as one group** — normalizing rewards globally instead of
per-prompt. Nothing crashes; the advantage signal is just quietly wrong, and the
reward curve is confounded.

**Mitigation.** Every record carries `rollout_id`. Group by it before per-group
normalization, and treat all of a rollout's fragments as one unit of advantage:

- Compute the advantage at the **rollout** level (one reward per rollout,
  normalized within the prompt's `n_samples_per_prompt` rollouts), then
  **broadcast** that advantage to every fragment of the rollout; or
- Wire a custom reward post-processor (`--custom-reward-post-process-path` in
  SLIME) that buckets records by `metadata["rollout_id"]` and normalizes across
  rollouts, not across fragments.

Do **not** feed fan-out records to a fixed-group reshape as if each fragment
were an independent sample.

## Smoke-test result

Validated path: **OpenHands → Turnstile → SGLang → SLIME (GRPO)** on Qwen3-1.7B
solving basic Python tasks, 60 GRPO steps on a difficulty-filtered subset.

- Training reward: **≈0.37 → ≈0.59** (first/last 10-step averages; the full-run
  regression slope is positive but shallow, r ≈ 0.35 — the curve is noisy).
- Held-out eval reward moved in the same direction, so the gain is not pure
  memorization.

Treat these as an **integration smoke test, not a benchmark**: the model is
small and the tasks are basic, and the sample size is modest enough that the
per-step curve is noisy rather than a clean monotone climb. The useful result is
the *shape*: the harness stayed OpenAI-compatible and untouched while the trainer
received token-native, correctly-masked, per-turn sequences. Feeding the trainer
**every** fragment (not just the longest) is what let reward move at all.

## Reproducing

You need an SGLang backend, a Turnstile proxy in front of it, an OpenHands agent
pointed at the proxy, and a SLIME trainer consuming the adapter output. The
adapter itself has no heavy dependencies and is unit-tested in
`python/turnstile/tests/test_slime_adapter.py`:

```bash
pip install -e "python/[test]"
pytest python/turnstile/tests/test_slime_adapter.py -v
```

The end-to-end training recipe (data prep, launch script, and the exact SLIME
GRPO flags) lives with the trainer-side example, since it depends on Megatron and
a GPU cluster that are out of scope for this repository. This document and the
adapter are the pieces that belong to Turnstile: the conversion contract and the
grouping pitfall.
