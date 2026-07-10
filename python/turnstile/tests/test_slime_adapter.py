from __future__ import annotations

import pytest

from turnstile.adapters import (
    SlimeTrainingRecord,
    fan_out_rollout,
    fragment_to_training_record,
)
from turnstile.types import TrainingSequence


def _seq(
    tokens: list[int],
    logprobs: list[float],
    segment_info: list[tuple[bool, int]],
    weight_versions: list[tuple[int, str]] | None = None,
) -> TrainingSequence:
    return TrainingSequence(
        tokens=tokens,
        logprobs=logprobs,
        segment_info=segment_info,
        weight_versions=weight_versions or [],
    )


class TestFragmentToTrainingRecord:
    def test_simple_prompt_then_response(self):
        # 2 input tokens, then 3 assistant tokens.
        seq = _seq(
            tokens=[10, 11, 20, 21, 22],
            logprobs=[0.0, 0.0, -0.5, -0.3, -0.1],
            segment_info=[(False, 2), (True, 3)],
        )
        rec = fragment_to_training_record(seq)
        assert rec.prompt_len == 2
        assert rec.response_length == 3
        assert rec.loss_mask == [1, 1, 1]
        assert rec.rollout_log_probs == [-0.5, -0.3, -0.1]
        assert rec.num_trained_tokens == 3

    def test_drops_leading_input_keeps_interleaved_observation(self):
        # sys/user input, assistant, observation (env), assistant.
        # The leading input run is dropped from the response region; the
        # interleaved observation run is kept as 0s so alignment holds.
        seq = _seq(
            tokens=[1, 1, 2, 2, 3, 3, 4],
            logprobs=[0.0, 0.0, -0.1, -0.2, 0.0, 0.0, -0.3],
            segment_info=[(False, 2), (True, 2), (False, 2), (True, 1)],
        )
        rec = fragment_to_training_record(seq)
        assert rec.prompt_len == 2
        assert rec.response_length == 5
        assert rec.loss_mask == [1, 1, 0, 0, 1]
        assert rec.rollout_log_probs == [-0.1, -0.2, 0.0, 0.0, -0.3]
        assert rec.num_trained_tokens == 3

    def test_zero_logprob_at_output_position_is_kept(self):
        # A 0.0 logprob at an assistant position is a real value, not missing.
        seq = _seq(
            tokens=[5, 6, 7],
            logprobs=[0.0, 0.0, -0.9],
            segment_info=[(False, 1), (True, 2)],
        )
        rec = fragment_to_training_record(seq)
        assert rec.rollout_log_probs == [0.0, -0.9]
        assert rec.loss_mask == [1, 1]
        assert rec.num_trained_tokens == 2

    def test_weight_versions_flattened_to_strings(self):
        seq = _seq(
            tokens=[1, 2, 3],
            logprobs=[0.0, -0.1, -0.2],
            segment_info=[(False, 1), (True, 2)],
            weight_versions=[(0, "default"), (1, "2")],
        )
        rec = fragment_to_training_record(seq)
        assert rec.weight_versions == ["default", "2"]

    def test_carries_rollout_metadata(self):
        seq = _seq([1, 2], [0.0, -0.1], [(False, 1), (True, 1)])
        rec = fragment_to_training_record(
            seq, rollout_id="grp-7", fragment_index=2, fragment_count=5
        )
        assert rec.rollout_id == "grp-7"
        assert rec.fragment_index == 2
        assert rec.fragment_count == 5

    def test_raises_when_no_output_segment(self):
        seq = _seq([1, 2], [0.0, 0.0], [(False, 2)])
        with pytest.raises(ValueError, match="no output"):
            fragment_to_training_record(seq)

    def test_raises_on_segment_token_mismatch(self):
        seq = _seq([1, 2, 3], [0.0, -0.1, -0.2], [(False, 1), (True, 1)])
        with pytest.raises(ValueError, match="segment_info lengths sum"):
            fragment_to_training_record(seq)

    def test_raises_on_logprob_length_mismatch(self):
        seq = _seq([1, 2, 3], [0.0, -0.1], [(False, 1), (True, 2)])
        with pytest.raises(ValueError, match="logprobs length"):
            fragment_to_training_record(seq)


class TestFanOutRollout:
    def test_one_record_per_fragment_trains_all_turns(self):
        # Two fragments: fragment A has 2 assistant tokens, fragment B has 3.
        # Fan-out must train on 2 + 3 = 5 tokens, not just the longest (3).
        frag_a = _seq(
            tokens=[1, 1, 2, 2],
            logprobs=[0.0, 0.0, -0.1, -0.2],
            segment_info=[(False, 2), (True, 2)],
        )
        frag_b = _seq(
            tokens=[1, 1, 1, 3, 3, 3],
            logprobs=[0.0, 0.0, 0.0, -0.3, -0.4, -0.5],
            segment_info=[(False, 3), (True, 3)],
        )
        records = fan_out_rollout([frag_a, frag_b], rollout_id="grp-1")
        assert len(records) == 2
        total_trained = sum(r.num_trained_tokens for r in records)
        assert total_trained == 5
        assert all(r.rollout_id == "grp-1" for r in records)
        assert [r.fragment_index for r in records] == [0, 1]
        assert all(r.fragment_count == 2 for r in records)

    def test_skip_empty_drops_untrainable_fragment(self):
        good = _seq([1, 2, 3], [0.0, -0.1, -0.2], [(False, 1), (True, 2)])
        empty = _seq([9, 9], [0.0, 0.0], [(False, 2)])  # no output segment
        records = fan_out_rollout([good, empty], skip_empty=True)
        assert len(records) == 1
        assert records[0].num_trained_tokens == 2

    def test_no_skip_empty_raises(self):
        good = _seq([1, 2, 3], [0.0, -0.1, -0.2], [(False, 1), (True, 2)])
        empty = _seq([9, 9], [0.0, 0.0], [(False, 2)])
        with pytest.raises(ValueError):
            fan_out_rollout([good, empty], skip_empty=False)

    def test_empty_rollout_yields_no_records(self):
        assert fan_out_rollout([]) == []


class TestSlimeTrainingRecordShape:
    def test_response_fields_are_aligned(self):
        # loss_mask and rollout_log_probs must both have length response_length,
        # which is exactly what SLIME asserts when ingesting a Sample.
        seq = _seq(
            tokens=[1, 1, 2, 2, 3],
            logprobs=[0.0, 0.0, -0.1, -0.2, -0.3],
            segment_info=[(False, 2), (True, 3)],
        )
        rec: SlimeTrainingRecord = fragment_to_training_record(seq)
        assert len(rec.loss_mask) == rec.response_length
        assert len(rec.rollout_log_probs) == rec.response_length
        assert rec.prompt_len + rec.response_length == len(rec.tokens)
