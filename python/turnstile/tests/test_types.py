from __future__ import annotations

import re
import subprocess
from pathlib import Path

from turnstile.types import TrainingSequence, TrainingSequencesResponse

_REPO_ROOT = Path(
    subprocess.check_output(
        ["git", "rev-parse", "--show-toplevel"],
        cwd=Path(__file__).parent,
        text=True,
    ).strip()
)

RUST_TRAINING_RS = (
    _REPO_ROOT / "crates" / "turnstile-core" / "src" / "training.rs"
)

RUST_TO_PYTHON_TYPE = {
    "Vec<u32>": "list[int]",
    "Vec<f64>": "list[float]",
    "Vec<SegmentInfo>": "list[tuple[bool, int]]",
    "Vec<(usize, String)>": "list[tuple[int, str]]",
    "Option<String>": "str | None",
    "Vec<TrainingImage>": "list[turnstile.types.TrainingImage]",
    "Vec<TrainingProcessedImage>": "list[turnstile.types.TrainingProcessedImage]",
    "Vec<TrainingSequence>": "list[turnstile.types.TrainingSequence]",
}


def _parse_rust_struct_fields(source: str, struct_name: str) -> dict[str, str]:
    pattern = (
        r"pub struct " + re.escape(struct_name) + r"\s*\{([^}]+)\}"
    )
    match = re.search(pattern, source)
    assert match, f"Rust struct {struct_name} not found in training.rs"
    body = match.group(1)
    fields: dict[str, str] = {}
    for line in body.strip().splitlines():
        field_match = re.match(r"\s*pub\s+(\w+):\s*(.+?),?\s*$", line)
        if field_match:
            fields[field_match.group(1)] = field_match.group(2).strip().rstrip(",")
    return fields


class TestTrainingSequence:
    def test_construction(self):
        seq = TrainingSequence(
            tokens=[1, 2, 3, 4, 5],
            logprobs=[-0.5, -1.2, -0.3],
            segment_info=[(False, 2), (True, 3)],
        )
        assert seq.tokens == [1, 2, 3, 4, 5]
        assert seq.logprobs == [-0.5, -1.2, -0.3]
        assert seq.segment_info == [(False, 2), (True, 3)]
        assert seq.weight_versions == []
        assert seq.routed_experts is None

    def test_segment_info(self):
        seq = TrainingSequence(
            tokens=[1, 2, 3],
            logprobs=[0.0, -0.1, -0.2],
            segment_info=[(False, 1), (True, 2)],
        )
        assert seq.segment_info == [(False, 1), (True, 2)]

    def test_weight_versions(self):
        seq = TrainingSequence(
            tokens=[1, 2],
            logprobs=[0.0, -0.1],
            segment_info=[(False, 1), (True, 1)],
            weight_versions=[(0, "default"), (1, "2")],
        )
        assert seq.weight_versions == [(0, "default"), (1, "2")]

    def test_routed_experts(self):
        seq = TrainingSequence(
            tokens=[1, 2],
            logprobs=[0.0, -0.1],
            segment_info=[(False, 1), (True, 1)],
            routed_experts="AQAAAAIAAAA=",
        )
        assert seq.routed_experts == "AQAAAAIAAAA="

    def test_equality(self):
        seq_a = TrainingSequence(
            tokens=[10, 20, 30],
            logprobs=[-0.1, -0.2],
            segment_info=[(False, 1), (True, 2)],
        )
        seq_b = TrainingSequence(
            tokens=[10, 20, 30],
            logprobs=[-0.1, -0.2],
            segment_info=[(False, 1), (True, 2)],
        )
        assert seq_a == seq_b

    def test_empty_sequence(self):
        seq = TrainingSequence(tokens=[], logprobs=[], segment_info=[])
        assert seq.tokens == []
        assert seq.logprobs == []
        assert seq.segment_info == []

    def test_multimodal_payloads(self):
        seq = TrainingSequence(
            tokens=[1, 2],
            logprobs=[0.0, -0.1],
            segment_info=[(False, 1), (True, 1)],
            images=[
                {
                    "image_ref_hex": "a" * 64,
                    "bytes": "iVBORw0KGgo=",
                }
            ],
            processed_images=[
                {
                    "image_ref_hex": "a" * 64,
                    "processor_family": "qwen_vl",
                    "image_grid_thw": [1, 2, 3],
                    "pixel_values_shape": [4, 5],
                    "pixel_values_fp32": "AAAAAA==",
                }
            ],
        )

        assert [image.model_dump() for image in seq.images] == [
            {
                "image_ref_hex": "a" * 64,
                "bytes": "iVBORw0KGgo=",
            }
        ]
        assert [image.model_dump() for image in seq.processed_images] == [
            {
                "image_ref_hex": "a" * 64,
                "processor_family": "qwen_vl",
                "image_grid_thw": [1, 2, 3],
                "pixel_values_shape": [4, 5],
                "pixel_values_fp32": "AAAAAA==",
            }
        ]


class TestTrainingSequencesResponse:
    def test_construction_with_sequences(self):
        response = TrainingSequencesResponse(
            sequences=[
                TrainingSequence(
                    tokens=[1, 2, 3],
                    logprobs=[-0.5],
                    segment_info=[(False, 2), (True, 1)],
                ),
                TrainingSequence(
                    tokens=[4, 5, 6, 7],
                    logprobs=[-0.3, -0.8],
                    segment_info=[(False, 2), (True, 2)],
                ),
            ]
        )
        assert len(response.sequences) == 2
        assert response.sequences[0].tokens == [1, 2, 3]
        assert response.sequences[1].tokens == [4, 5, 6, 7]

    def test_empty_sequences(self):
        response = TrainingSequencesResponse(sequences=[])
        assert response.sequences == []


class TestRustSync:
    """Verify Python types stay in sync with the Rust struct definitions."""

    def test_training_sequence_fields_match_rust(self):
        rust_source = RUST_TRAINING_RS.read_text()
        rust_fields = _parse_rust_struct_fields(rust_source, "TrainingSequence")

        python_fields = {
            name: str(field.annotation)
            for name, field in TrainingSequence.model_fields.items()
        }

        assert set(rust_fields.keys()) == set(python_fields.keys()), (
            f"Field name mismatch: rust={set(rust_fields.keys())}, "
            f"python={set(python_fields.keys())}"
        )

        for field_name, rust_type in rust_fields.items():
            expected_python_type = RUST_TO_PYTHON_TYPE[rust_type]
            assert python_fields[field_name] == expected_python_type, (
                f"Type mismatch for {field_name}: "
                f"rust {rust_type} -> expected {expected_python_type}, "
                f"got {python_fields[field_name]}"
            )

    def test_training_sequences_response_fields_match_rust(self):
        rust_source = RUST_TRAINING_RS.read_text()
        rust_fields = _parse_rust_struct_fields(
            rust_source, "TrainingSequencesResponse"
        )

        python_fields = {
            name: str(field.annotation)
            for name, field in TrainingSequencesResponse.model_fields.items()
        }

        assert set(rust_fields.keys()) == set(python_fields.keys()), (
            f"Field name mismatch: rust={set(rust_fields.keys())}, "
            f"python={set(python_fields.keys())}"
        )

        for field_name, rust_type in rust_fields.items():
            expected_python_type = RUST_TO_PYTHON_TYPE[rust_type]
            assert python_fields[field_name] == expected_python_type, (
                f"Type mismatch for {field_name}: "
                f"rust {rust_type} -> expected {expected_python_type}, "
                f"got {python_fields[field_name]}"
            )
