# SGLang Patch: Caller `input_ids` Authoritative on Raw-Image `/generate`

Status: design. No code changes yet. Updated 2026-06-01.

Companion to [`2026-05-28-sglang-multimodal-compatibility.md`](./2026-05-28-sglang-multimodal-compatibility.md).
That doc enumerates the landscape; this doc describes the short-term SGLang
patch that would make caller-provided `input_ids` authoritative on the raw-image
`/generate` path.

## Goal

Eliminate the silent retokenization-drift surface for Turnstile multimodal
training.

Today: Turnstile sends `input_ids` plus raw-image `image_data`. SGLang's
multimodal processor decodes those `input_ids` back to text, runs the HF
processor on the raw images, builds visual tensors and metadata, and returns its
own `input_ids`. The shared tokenizer manager then overwrites the caller's
`input_ids` with the processor-derived ids.

After patch: SGLang still runs the HF processor on raw images, because HTTP
tensor transport does not exist yet. But when an opt-in authoritative mode is
enabled and the caller provided `input_ids`, SGLang:

1. computes the normal processor-derived clean prompt ids,
2. compares them exactly against the caller-provided ids,
3. fails before inference if they differ, and
4. otherwise sends the caller-provided ids to the scheduler.

This converts a silent correctness risk into a loud request-time failure.

## Key Finding

The patch should be model-agnostic at SGLang's shared tokenizer-manager boundary,
not Qwen-specific.

The shared overwrite point is in `python/sglang/srt/managers/tokenizer_manager.py`.
In both the local Slime venv's SGLang `0.5.2` and the Slime Docker target
`v0.5.9`, the flow is:

```python
if obj.input_ids is not None:
    input_ids = obj.input_ids

...

mm_inputs = await self.mm_processor.process_mm_data_async(...)

if mm_inputs and "input_ids" in mm_inputs:
    input_ids = mm_inputs["input_ids"]
```

That is the model-agnostic place where SGLang stops using the caller's ids and
starts using the multimodal processor's ids. A shared opt-in patch there can
validate any multimodal processor that returns comparable clean `input_ids`.

Model-specific patches should only be needed for model families whose processors
do not return comparable clean ids, or whose metadata is coupled to rewritten ids
in a way the shared assertion cannot validate.

## Non-goals

- Avoiding the duplicate HF processor pass on raw images. That requires a
  tensor-safe HTTP transport or Python bridge.
- Sending `format=processor_output` dicts from Turnstile today. JSON turns
  tensors into lists, which is not enough for current Qwen model code.
- Adding a prompt-token echo field. Useful for debugging, but this patch asserts
  before inference instead of validating after the response.
- Claiming generic support for every VLM. The shared patch is generic, but each
  model family still needs at least one integration test before Turnstile claims
  support for it.

## Proposed Patch

Patch lands in the SGLang patch applied by Slime's Docker build. The exact patch
directory depends on the image target; the current Slime Dockerfile defaults to
`docker/patch/v0.5.9/sglang.patch`.

### 1. Add an opt-in server flag

Add a boolean field to `ServerArgs` and a CLI flag:

```python
mm_input_ids_authoritative: bool = False
```

```python
parser.add_argument(
    "--mm-input-ids-authoritative",
    action="store_true",
    help=(
        "When multimodal requests include input_ids, assert that the "
        "multimodal processor's clean prompt ids match the caller ids, "
        "then preserve the caller ids for inference."
    ),
)
```

Default must be off so normal SGLang users keep upstream behavior. Many users
send text plus raw images and rely on the processor to produce the final prompt
ids.

### 2. Patch the shared tokenizer-manager overwrite

Conceptual diff against `v0.5.9`:

```diff
@@ async def _tokenize_one_request(...):
         if self.mm_processor and obj.contains_mm_input():
             ...
             mm_inputs = await self.mm_processor.process_mm_data_async(
                 image_data=obj.image_data,
                 audio_data=obj.audio_data,
                 input_text=input_text or input_ids,
                 request_obj=obj,
                 max_req_input_len=self.max_req_input_len,
             )
-
-            if mm_inputs and "input_ids" in mm_inputs:
-                input_ids = mm_inputs["input_ids"]
+            if mm_inputs and "input_ids" in mm_inputs:
+                processor_input_ids = _normalize_mm_input_ids(mm_inputs["input_ids"])
+                caller_input_ids = _normalize_caller_input_ids(obj.input_ids)
+
+                if (
+                    self.server_args.mm_input_ids_authoritative
+                    and caller_input_ids is not None
+                ):
+                    if processor_input_ids != caller_input_ids:
+                        raise SGLangMultimodalIDMismatch(
+                            rid=getattr(obj, "rid", None),
+                            caller_len=len(caller_input_ids),
+                            processor_len=len(processor_input_ids),
+                            first_diff=_first_diff_index(
+                                caller_input_ids, processor_input_ids
+                            ),
+                        )
+                    input_ids = caller_input_ids
+                else:
+                    input_ids = processor_input_ids
```

Helpers can live near the tokenizer-manager code:

```python
def _normalize_caller_input_ids(raw):
    if raw is None:
        return None
    if isinstance(raw, list) and raw and isinstance(raw[0], list):
        raise ValueError(
            "mm_input_ids_authoritative currently supports single-prompt "
            "input_ids only"
        )
    return [int(x) for x in raw]


def _normalize_mm_input_ids(raw):
    if raw is None:
        raise ValueError("multimodal processor returned no input_ids")
    if hasattr(raw, "tolist"):
        raw = raw.tolist()
    if isinstance(raw, list) and raw and isinstance(raw[0], list):
        raise ValueError("multimodal processor returned batched input_ids")
    return [int(x) for x in raw]


def _first_diff_index(a: list[int], b: list[int]) -> int:
    for i in range(min(len(a), len(b))):
        if a[i] != b[i]:
            return i
    return min(len(a), len(b))


class SGLangMultimodalIDMismatch(ValueError):
    def __init__(self, rid, caller_len, processor_len, first_diff):
        super().__init__(
            "caller input_ids do not match processor-derived input_ids "
            f"(rid={rid}, caller_len={caller_len}, "
            f"processor_len={processor_len}, first_diff_at={first_diff}). "
            "Turnstile and SGLang disagree on tokenization or image-pad "
            "expansion for this multimodal request."
        )
```

This is intentionally an assertion plus preservation. We do not simply trust the
caller silently: if Turnstile's local processor, tokenizer, or image-pad
expansion drifts from SGLang's, the request fails before inference.

### 3. Slime launch wiring

In Slime's SGLang server launcher, pass `--mm-input-ids-authoritative` only for
Turnstile multimodal training runs. Do not enable it by default for general
SGLang serving.

## Why This Works For Qwen

For Qwen-VL/Qwen3-VL in SGLang `v0.5.9`, `QwenVLImageProcessor.process_mm_data_async`
does the following:

1. `load_mm_data(...)` receives `input_text=(input_text or input_ids)`. For
   Turnstile requests, that means it receives the caller-provided `input_ids`.
2. The loader decodes those ids back to text so the HF processor can process
   text plus raw images.
3. `process_and_combine_mm_data(...)` calls the HF processor. It returns:
   - `ret["input_ids"]`, the processor-derived clean prompt ids,
   - `mm_items`, including offsets for image/video spans,
   - image/video tensors and grid metadata.
4. Qwen computes M-RoPE using the processor-derived clean `input_ids` and
   `image_grid_thw` / `video_grid_thw`.
5. Qwen returns a dict containing:

```python
{
    "input_ids": input_ids.tolist(),
    "mm_items": mm_items,
    "im_start_id": self.vision_start_token_id,
    "im_end_id": self.vision_end_token_id,
    "im_token_id": self.mm_tokens.image_token_id,
    "video_token_id": self.mm_tokens.video_token_id,
    "audio_token_id": self.mm_tokens.audio_token_id,
    "mrope_positions": mrope_positions,
    "mrope_position_delta": mrope_position_delta,
}
```

The shared authoritative patch then compares Qwen's returned clean ids to
Turnstile's caller ids.

If they match, preserving the caller ids is safe for Qwen because all Qwen
metadata was computed for an identical token sequence:

- `mm_items.offsets` point at the same image-token spans.
- M-RoPE positions were computed for the same sequence.
- The scheduler later applies the same model-specific `pad_input_ids(...)`
  step, replacing image-token positions with per-image hash pad values for
  cache/prefix behavior.
- The visual embeddings are still injected using `mm_items` as before.

If they do not match, the request fails before the scheduler and before model
inference. That is exactly the desired failure mode.

## What This Does Not Validate

This patch validates prompt-token agreement. It does not validate that
Turnstile's local processed image tensors are bitwise identical to SGLang's
image tensors. SGLang is still independently running the HF processor on raw
images.

The remaining duplicated-processing risks are:

- image resize behavior,
- image normalization,
- `image_grid_thw`,
- M-RoPE metadata,
- processor version/config drift.

Focused integration tests are still required for the exact Qwen model/config
Turnstile runs. The long-term fix is still processed multimodal tensor support
over a tensor-safe SGLang HTTP API.

## Test Plan

1. **Tokenizer-manager unit tests with a fake multimodal processor.**
   - Flag off: processor ids overwrite caller ids, matching upstream behavior.
   - Flag on, matching ids: caller ids are preserved.
   - Flag on, mismatching ids: `SGLangMultimodalIDMismatch` is raised.
   - Flag on, caller sent text but no `input_ids`: upstream behavior is used, or
     the request is rejected if we choose a stricter Turnstile-only contract.
   - Batched input ids: rejected until explicitly implemented.

2. **Qwen processor integration test.**
   Run the actual Qwen multimodal processor on a small image and prompt. Assert
   that Turnstile's locally computed prompt ids exactly match Qwen's returned
   clean `input_ids`. Then run through the patched tokenizer-manager path and
   assert no mismatch.

3. **Turnstile end-to-end test.**
   Send a multimodal chat completion through Turnstile to patched SGLang and
   assert the request succeeds. Add one negative test by perturbing one
   Turnstile prompt token and asserting SGLang returns a clean mismatch error.

## Rollout

1. Land the shared tokenizer-manager patch and server flag in the Slime SGLang
   patch file used by the target Docker image.
2. Wire `--mm-input-ids-authoritative` only for Turnstile multimodal training.
3. Run the Qwen multimodal integration test.
4. Run a representative Turnstile multimodal training smoke test.
5. Keep the flag off for non-Turnstile serving.

## Forward Path

Upstream SGLang `main` already has work toward preserving caller `input_ids`
when all multimodal inputs are preprocessed. Once that reaches a release and
HTTP can carry processed tensors safely, the cleaner solution is:

1. Turnstile sends prompt ids plus processed multimodal tensors/metadata.
2. SGLang uses the all-preprocessed fast path.
3. SGLang does not rerun the image processor and does not recompute prompt ids.

Until then, the shared authoritative-inputs patch is the right short-term shape:
small, opt-in, model-agnostic at the request boundary, and validated for Qwen by
an exact comparison before inference.
