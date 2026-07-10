"""Convert Turnstile training sequences into SLIME-ready training records.

`SLIME <https://github.com/THUDM/slime>`_ trains on token-level samples: each
sample carries the full token ids, a ``response_length``, a per-response-token
``loss_mask``, and the rollout-time ``logprobs``. Turnstile already exports every
piece of that in its generic :class:`~turnstile.types.TrainingSequence` schema;
this module does the mechanical conversion. It deliberately imports nothing from
``slime`` so the client stays installable without a trainer present — the output
is a plain :class:`SlimeTrainingRecord` (a typed dict-like) that a caller copies
onto its ``slime.utils.types.Sample`` objects.

Segment layout
--------------
``TrainingSequence.segment_info`` is run-length encoded as
``list[tuple[is_output, length]]`` covering every token in order. Input
(prompt/observation) runs have ``is_output=False``; assistant-generated runs
have ``is_output=True``. ``logprobs`` has the same length as ``tokens`` and is
``0.0`` at input positions. An output-position ``0.0`` is a *real* value (top-1
with probability 1 under deterministic sampling), not missing data — it is kept.

The "response region" starts at the first output token. ``prompt_len`` is the
number of leading input tokens before it. Everything from ``prompt_len`` onward
is trainable, with ``loss_mask`` selecting the assistant tokens (1) and masking
out any observation tokens interleaved between assistant turns (0).

Multi-turn rollouts and fan-out
-------------------------------
A single multi-turn agent rollout issues one chat-completions call per turn.
Turnstile merges consecutive calls into one sequence when their tokens line up
as a clean prefix extension, but a re-rendered tool turn (new chat-template
markers, observation text) shifts token boundaries and forces a new sequence.
One rollout therefore yields **one or more** :class:`TrainingSequence`
"fragments", each an independent ``[input tokens][assistant tokens]`` span.

:func:`fan_out_rollout` converts every fragment of a rollout into its own record,
all sharing the rollout's reward, so gradient lands on *every* turn's assistant
tokens rather than only the longest fragment.

.. warning::
   **GRPO advantage grouping.** Because a rollout produces a *variable* number
   of fragments, the number of records per rollout is not constant. Trainers
   that normalize advantages within fixed-size groups (e.g. SLIME's default
   GRPO, which reshapes the flat reward list to
   ``(-1, n_samples_per_prompt)``) will mis-group fan-out records if they are
   treated as independent samples. Group by :attr:`SlimeTrainingRecord.rollout_id`
   (or assign the advantage at the rollout level and broadcast it to that
   rollout's fragments) before per-group normalization. See
   ``docs/openhands-slime-integration.md`` for a worked example.
"""

from __future__ import annotations

from dataclasses import dataclass

from turnstile.types import TrainingSequence


@dataclass
class SlimeTrainingRecord:
    """Token-level training payload for one Turnstile fragment.

    A caller copies these fields onto a ``slime.utils.types.Sample``::

        sample.tokens = record.tokens
        sample.response_length = record.response_length
        sample.loss_mask = record.loss_mask
        sample.rollout_log_probs = record.rollout_log_probs

    Attributes:
        tokens: Full token ids for the fragment (input + response).
        prompt_len: Number of leading input tokens before the first assistant
            token. The trainable response region is ``tokens[prompt_len:]``.
        response_length: ``len(tokens) - prompt_len``; length of ``loss_mask``
            and ``rollout_log_probs``.
        loss_mask: 0/1 list over the response region — 1 at assistant tokens,
            0 at interleaved observation/template tokens.
        rollout_log_probs: Per-token logprobs over the response region.
        weight_versions: Backend weight-version strings recorded for the
            fragment (SGLang reports one per token offset that changed version).
        num_trained_tokens: Count of 1s in ``loss_mask`` (assistant tokens).
        rollout_id: Identifier shared by every fragment of the same rollout
            (the Turnstile group id). Use it for GRPO advantage grouping.
        fragment_index: 0-based index of this fragment within the rollout.
        fragment_count: Total number of fragments emitted for the rollout.
    """

    tokens: list[int]
    prompt_len: int
    response_length: int
    loss_mask: list[int]
    rollout_log_probs: list[float]
    weight_versions: list[str]
    num_trained_tokens: int
    rollout_id: str | None = None
    fragment_index: int = 0
    fragment_count: int = 1


def _split_segments(segment_info: list[tuple[bool, int]]) -> tuple[int, list[int]]:
    """Split an RLE segment list into ``(prompt_len, response_loss_mask)``.

    Args:
        segment_info: Run-length-encoded ``(is_output, length)`` pairs covering
            every token of a fragment in order.

    Returns:
        ``prompt_len`` — the number of leading input tokens before the first
        output (assistant) segment — and ``response_loss_mask`` — a 0/1 list
        over the response region (everything from ``prompt_len`` onward), 1 at
        output positions and 0 at interleaved observation positions.

    Raises:
        ValueError: if the fragment contains no output segment.
    """
    prompt_len = 0
    seen_output = False
    for is_output, length in segment_info:
        if is_output:
            seen_output = True
            break
        prompt_len += length

    if not seen_output:
        raise ValueError("Turnstile fragment has no output (assistant) segments.")

    loss_mask: list[int] = []
    for is_output, length in segment_info:
        # Skip the leading input segments (those before the first output run);
        # the response region starts at the first output segment. Once we have
        # started the response region, interleaved input runs are kept as 0s.
        if not is_output and not loss_mask:
            continue
        loss_mask.extend([1 if is_output else 0] * length)
    return prompt_len, loss_mask


def fragment_to_training_record(
    sequence: TrainingSequence,
    *,
    rollout_id: str | None = None,
    fragment_index: int = 0,
    fragment_count: int = 1,
) -> SlimeTrainingRecord:
    """Extract SLIME training fields from a single Turnstile fragment.

    Args:
        sequence: One :class:`~turnstile.types.TrainingSequence`, e.g. an element
            of ``proxy.get_training_sequences(group_id)``.
        rollout_id: Optional identifier shared across the rollout's fragments.
        fragment_index: 0-based index of this fragment within the rollout.
        fragment_count: Total number of fragments emitted for the rollout.

    Returns:
        A :class:`SlimeTrainingRecord` with token ids, prompt length, response
        loss mask, response logprobs, and weight versions.

    Raises:
        ValueError: if ``segment_info`` / ``logprobs`` lengths are inconsistent
            with ``tokens``, or the fragment has no trainable response span.
    """
    tokens = [int(t) for t in sequence.tokens]
    logprobs = [float(lp) for lp in sequence.logprobs]
    segments = [(bool(is_out), int(length)) for is_out, length in sequence.segment_info]
    weight_versions = [str(ver) for _, ver in sequence.weight_versions]

    segment_total = sum(length for _, length in segments)
    if segment_total != len(tokens):
        raise ValueError(
            f"segment_info lengths sum to {segment_total} but fragment has "
            f"{len(tokens)} tokens."
        )
    if len(logprobs) != len(tokens):
        raise ValueError(
            f"fragment logprobs length {len(logprobs)} != tokens length "
            f"{len(tokens)}."
        )

    prompt_len, loss_mask = _split_segments(segments)
    response_length = len(tokens) - prompt_len
    if response_length <= 0:
        raise ValueError("Turnstile fragment has no trainable response span.")
    if len(loss_mask) != response_length:
        raise ValueError(
            f"loss_mask length {len(loss_mask)} != response_length "
            f"{response_length}."
        )

    num_trained_tokens = sum(loss_mask)
    if num_trained_tokens == 0:
        raise ValueError("Turnstile fragment loss_mask has no trainable tokens.")

    return SlimeTrainingRecord(
        tokens=tokens,
        prompt_len=prompt_len,
        response_length=response_length,
        loss_mask=loss_mask,
        rollout_log_probs=logprobs[prompt_len:],
        weight_versions=weight_versions,
        num_trained_tokens=num_trained_tokens,
        rollout_id=rollout_id,
        fragment_index=fragment_index,
        fragment_count=fragment_count,
    )


def fan_out_rollout(
    sequences: list[TrainingSequence],
    *,
    rollout_id: str | None = None,
    skip_empty: bool = False,
) -> list[SlimeTrainingRecord]:
    """Convert every fragment of one rollout into its own training record.

    All records share ``rollout_id`` and are tagged with their position, so a
    trainer can put gradient on every turn's assistant tokens while still
    grouping the fragments back together for GRPO advantage normalization (see
    the module-level warning).

    Args:
        sequences: The fragments returned for one rollout, e.g.
            ``proxy.get_training_sequences(group_id)``.
        rollout_id: Identifier shared across the rollout's fragments (typically
            the Turnstile group id).
        skip_empty: If True, silently drop fragments that carry no trainable
            tokens instead of raising. Useful when an aborted turn produced no
            assistant output but you still want the other turns.

    Returns:
        One :class:`SlimeTrainingRecord` per (kept) fragment.

    Raises:
        ValueError: if ``skip_empty`` is False and a fragment has no trainable
            response span.
    """
    fragment_count = len(sequences)
    records: list[SlimeTrainingRecord] = []
    for index, sequence in enumerate(sequences):
        try:
            record = fragment_to_training_record(
                sequence,
                rollout_id=rollout_id,
                fragment_index=index,
                fragment_count=fragment_count,
            )
        except ValueError:
            if skip_empty:
                continue
            raise
        records.append(record)
    return records
