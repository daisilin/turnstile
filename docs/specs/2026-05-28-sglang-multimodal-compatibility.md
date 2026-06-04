# SGLang Multimodal Compatibility Notes

Status as of 2026-05-28. Practical plan updated 2026-06-01.

This note summarizes what we found while checking whether Turnstile can send
preprocessed multimodal inputs to SGLang instead of sending raw images.

## Quick Overview

Turnstile currently calls SGLang over HTTP:

- Turnstile builds a `/generate` JSON body with `input_ids`.
- For multimodal requests, Turnstile currently sends `image_data` as raw base64
  image data URLs.
- SGLang then re-runs its own image processor to recover `pixel_values`,
  `image_grid_thw`, M-RoPE metadata, and related model inputs. In the current
  raw-image path used by Turnstile with Slime's pinned SGLang `0.5.2`, SGLang
  recomputes the prompt token ids from the multimodal processor output and
  replaces the `input_ids` that Turnstile sent.

## Raw Image `/generate` Path

When Turnstile sends raw image data URLs, SGLang is not just attaching visual
tensors beside the exact token sequence from Turnstile. The flow is:

1. The `/generate` request enters SGLang with caller-provided `input_ids`.
2. Because `image_data` is present, the tokenizer manager calls the multimodal
   processor with `input_text=(input_text or input_ids)`.
3. For raw image strings, the all-preprocessed fast path does not apply.
4. If the prompt is a list of token ids, SGLang decodes those ids back to text so
   the multimodal processor can operate on text plus images.
5. The processor loads the raw image bytes and calls the HF processor. For Qwen
   VL style models, this computes image tensors, `image_grid_thw`, and an
   expanded token sequence containing the right number of image-pad tokens.
6. The Qwen logic computes M-RoPE metadata from the expanded token sequence and
   grid metadata.
7. The multimodal processor returns `input_ids`.
8. The tokenizer manager replaces the request's current `input_ids` with those
   returned multimodal `input_ids`.

For the current Turnstile + Slime pin path, the exact inference prompt ids are
the multimodal processor's `ret["input_ids"].flatten().tolist()`. The
caller-provided ids are used as a temporary representation to reconstruct the
prompt text; they are not the final ids sent to the scheduler/model.

This has an important Qwen-VL consequence: the caller-provided token ids must be
a **template-level placeholder carrier**, not Turnstile's expanded training
sequence. If Turnstile sends a decoded prompt containing many consecutive
`<|image_pad|>` tokens for one image, Qwen3-VL's HF processor treats those as
many image placeholders and can fail before inference. The current Turnstile
raw-image path therefore collapses each expanded
`<|vision_start|><|image_pad|>*<|vision_end|>` span to
`<|vision_start|><|image_pad|><|vision_end|>` only in the SGLang `/generate`
request. Turnstile still stores expanded ids in memory and in training
sequences.

For released SGLang versions we checked, including the current Slime pin
`0.5.2` and latest release `0.5.12.post1`, that replacement is the important
behavior: raw-image generation uses SGLang-computed prompt ids rather than the
exact prompt ids Turnstile sent.

Current SGLang `main` has a Qwen-specific nuance: after recomputing the raw-image
processor output, Qwen reuses the caller's list of `input_ids` if its length
matches the processor-produced length. That is still not an exact-token
assertion, and if the lengths differ the processor-produced ids win. The
stronger invariant only exists on `main` for the all-preprocessed path, where
`input_ids` plus `format: "processor_output"` / `format:
"precomputed_embedding"` can avoid the detokenize/retokenize path.

## Prompt-Token Logprob Hack

SGLang has no dedicated `/generate` response field that says "these are the
exact prompt token ids I used." There is a workaround:

1. Send `return_logprob=true`.
2. Send `logprob_start_len=0`.
3. Read `meta_info.input_token_logprobs` from the response.
4. Extract the token id from each returned logprob tuple.

This works because SGLang builds `input_token_logprobs_idx` from
`req.origin_input_ids[logprob_start_len:]`. With `logprob_start_len=0`, that
index list spans the prompt.

We should not treat this as equivalent to first-class prompt-token echo support:

1. It asks SGLang to compute prompt logprobs. That is extra model work over the
   prompt, extra memory movement, and a larger HTTP response. A true
   `prompt_token_ids` field would be a cheap metadata echo.
2. The field is shaped for scoring, not validation. Each entry is a logprob
   record containing a value, token id, and optional token text. Turnstile would
   need to parse those records and ignore the logprob values.
3. The returned token ids are tied to SGLang's logprob path. In multimodal
   requests, SGLang can replace image-token positions with per-image hash pad
   values for prefix/cache behavior. The logprob response then clips those
   padded hash values to `0` to avoid detokenization errors. That means the
   response is not a lossless echo of every internal prompt id in multimodal
   spans.
4. It is not an assertion. It can help us observe a mismatch after the fact, but
   it does not make SGLang use Turnstile's tokens, and it does not fail the
   request unless Turnstile adds its own comparison and error handling.

The workaround is still useful for an HTTP smoke test. It exercises the real
Turnstile-to-SGLang wire path: JSON request construction, base64 image transport,
SGLang request parsing, multimodal routing, prompt length, response shape, and
Turnstile response parsing. It should not be the only token-parity proof because
the image-pad positions are lossy in this response path.

There are three separate questions that are easy to conflate:

1. **Can SGLang accept a dict that looks like HF processor output?**
   Newer SGLang versions can. The type surface accepts `Dict` entries in
   `image_data`, and newer docs describe `format: "processor_output"` and
   `format: "precomputed_embedding"`.

2. **Can SGLang use real processed tensors?**
   Yes through the Python `Engine.generate(...)` path, because Python can pass
   actual `torch.Tensor` objects in the `image_data` dict.

3. **Can Turnstile send processed tensors over HTTP JSON today?**
   Not cleanly. HTTP JSON turns tensors into lists unless there is an explicit
   tensor serialization/deserialization layer. In the Qwen paths we inspected,
   the model code expects tensors and calls operations like `torch.cat(...)`.
   Plain JSON lists are not sufficient.

The other major issue was token preservation. In our pinned SGLang version
(`0.5.2`), and in the latest released SGLang (`0.5.12.post1`), passing
pre-tokenized `input_ids` together with preprocessed multimodal dicts can still
go through a detokenize/retokenize path. Current SGLang `main` has unreleased
patches that add an all-preprocessed fast path and preserve the passed
`input_ids`.

## Compatibility Matrix

| SGLang version | Does it accept processed image data via Python library? | Does it accept processed image data via HTTP? | Does it use the passed processed image data, or recompute it? | Does it use the passed tokens, or recompute them? | Does it support returning all prompt tokens back? |
| --- | --- | --- | --- | --- | --- |
| Current Slime pin: `0.5.2` | **Partial.** The Python API accepts `Dict` items in `image_data`, and a dict with tensor values can flow into multimodal item construction. This is not the newer documented `processor_output` path. | **Not usable for Turnstile tensor payloads.** The HTTP schema can accept JSON dicts, but JSON tensors arrive as lists. The Qwen model path expects tensors. | **Uses passed processed image data when tensors arrive as tensors.** If the dict contains real tensors, SGLang builds multimodal items from those tensors. If raw image strings are passed, SGLang processes the raw images itself. | **Recomputes tokens in the preprocessed multimodal path.** With `input_ids` plus multimodal dicts, it decodes the ids to text and later tokenizes `base_output.input_text` again. | **No direct prompt-token-id field.** `input_token_logprobs` can expose token ids with `return_logprob=true` and `logprob_start_len=0`, but it is a scoring side channel and multimodal hash pad positions may be clipped. Turnstile does not currently request it. |
| Latest release: `0.5.12.post1` | **Yes for Python.** Released docs/API support `format: "processor_output"` and `format: "precomputed_embedding"` when passed through Python with real tensors. | **Not usable for Turnstile tensor payloads without extra serialization.** The HTTP schema accepts dict-shaped `image_data`, but JSON does not preserve tensors as tensors. | **Uses passed processed image data when tensors arrive as tensors.** It does not need to rerun the raw image processor for `processor_output` / `precomputed_embedding` dicts. | **Still recomputes tokens in the path we care about.** This release has no all-preprocessed fast path; it decodes list `input_ids` to text and can fall back to tokenizing that text. | **No direct prompt-token-id field.** Same `input_token_logprobs` workaround and caveats. |
| SGLang `main` after `#26116`, `#26117`, `#26101`, `#26094` | **Yes for Python.** This is the cleanest supported route for preprocessed tensors because tensors remain `torch.Tensor` objects. | **Schema accepts it, but tensor transport is still the blocker for Turnstile.** A JSON dict can enter the HTTP endpoint, but tensor fields need an explicit encoding/decoding layer before Qwen model code can use them. | **Uses passed processed image data when tensors arrive as tensors.** The preprocessed path builds multimodal items from the supplied processor output / embeddings. | **Uses passed tokens for all-preprocessed inputs.** `main` has an early return when `prompt` is a token-id list and all multimodal data is preprocessed. It preserves `input_ids` instead of detokenizing and retokenizing. | **No direct prompt-token-id field.** Same `input_token_logprobs` workaround and caveats. |

## Relevant Mainline Changes

The important token-preservation and metadata fixes are currently on SGLang
`main`, but are not in any release tag through `v0.5.12.post1`.

| PR / commit | Mainline merge time | Why it matters |
| --- | --- | --- |
| `#26116` / `19b60a4f9` | 2026-05-23 08:01:05 UTC | Reuses Qwen pretokenized ids from preprocessed input. |
| `#26117` / `774b29dad` | 2026-05-23 09:02:44 UTC | Adds the preprocessed fast path that preserves `input_ids`. |
| `#26101` / `4c2b32bfb` | 2026-05-24 07:43:21 UTC | Accepts precomputed multimodal metadata. |
| `#26094` / `72c1582d4` | 2026-05-25 01:09:47 UTC | Fixes Qwen-VL grid collection from split multimodal items. |

The latest released version checked from PyPI and git tags is
`0.5.12.post1`. That tag predates these mainline fixes.

## What This Means For Turnstile

Current Turnstile cannot simply switch from raw `image_data` URLs to processed
tensor dicts over HTTP.

To make that work, we would need one of:

1. A tensor-safe HTTP encoding, such as base64-encoded tensor payloads with
   dtype/shape metadata, plus SGLang-side decoding back to `torch.Tensor`.
2. A Python bridge or in-process Python SGLang client path so tensors never
   cross a JSON boundary.
3. Continue sending raw images to SGLang for generation, while Turnstile keeps
   producing processed tensors for training.

If we only need partial validation of the final prompt token ids that SGLang
used, the `input_token_logprobs` workaround above can be useful. It is not a
substitute for a dedicated `prompt_token_ids` response field or a SGLang-side
assertion that the request's final prompt ids equal Turnstile's expected ids.

## Options

For the current Slime-pinned SGLang `0.5.2`, all raw-image options share one
important limitation: SGLang still runs its own image processor. That means
Turnstile and SGLang must stay aligned on tokenizer, chat-template output,
processor version, image resizing rules, image grid calculation, and M-RoPE
metadata.

1. **Raw images plus integration tests.**
   Turnstile sends `input_ids` and raw `image_data` to the existing unpatched
   SGLang backend. The initial PR should rely on two kinds of tests:

   - **Exact processor parity test:** compare Turnstile's locally constructed
     clean prompt ids against SGLang's multimodal processor clean prompt ids
     before scheduler-side hash padding. This is the exact token-parity proof.
   - **HTTP smoke/parity test:** send the real Turnstile `/generate` request to
     SGLang and use `return_logprob=true` plus `logprob_start_len=0` to verify
     text/special-token positions, prompt length, image-span position/shape, and
     response parsing. This proves the wire path is wired correctly, but it is
     not exact inside image-pad spans.

2. **Optional runtime diagnostic with `return_logprob`.**
   Turnstile could request `return_logprob=true` and `logprob_start_len=0` in
   live traffic and check the returned prompt-token view. The check should
   compare non-image positions exactly and treat positions where Turnstile
   expected `image_pad_token_id` as wildcard or zero-clipped positions. This is
   useful for observability, but it is not a hard correctness guarantee because
   image-pad spans are lossy in the logprob response and visual tensors/metadata
   are still independently computed by SGLang.

3. **Patch SGLang to use caller `input_ids` as authoritative for raw-image
   requests.**
   SGLang still processes raw images to compute visual tensors and metadata, but
   it does not replace the caller's clean prompt ids with processor-generated
   prompt ids. The patch should still compute the processor's clean prompt ids
   and assert they match the caller's `input_ids` before inference. That gives us
   the useful part of "return prompt ids" and "expected prompt ids" without a
   large token echo response or prompt-logprob overhead. This is the strongest
   short-term raw-image option, but it still leaves duplicated image processing.
   Prefer implementing this as an explicit opt-in contract at SGLang's shared
   tokenizer-manager/request boundary, not as a Qwen-only behavior. Model-specific
   patches should only be needed if a processor cannot return comparable clean
   prompt ids or if its metadata is tied to rewritten ids in a way the shared
   assertion cannot validate.

For a future SGLang release, the cleaner target would be an upstream
contribution to SGLang:

4. **Add processed multimodal tensor support to SGLang's HTTP API.**
   The contribution would let HTTP `/generate` accept prompt ids plus processed
   multimodal tensors, such as `pixel_values`, `image_grid_thw`, and any needed
   metadata. Current SGLang `main` already has an all-preprocessed fast path that
   preserves caller `input_ids` when the multimodal inputs are preprocessed, so
   the missing piece is an HTTP transport that can carry tensors correctly.
   Plain JSON lists are too bulky and do not preserve tensor semantics, so this
   likely needs multipart binary, base64 tensor blobs with dtype/shape metadata,
   npy/npz payloads, shared memory, or a Python bridge.

## Current Plan

1. **Initial PR: keep SGLang unpatched and prove parity with tests.**
   Continue sending raw images to SGLang with a collapsed placeholder-carrier
   prompt. Add focused tests for the exact Qwen/model/config path Turnstile will
   run:

   - exact in-process processor parity for clean prompt ids,
   - live Qwen3-VL SGLang e2e coverage for raw-image `/generate`,
   - optional HTTP smoke/parity testing using the prompt-token logprob
     workaround.

   The live e2e covers the real serving path. The logprob workaround, if used,
   should not be described as exact proof of image-pad token equality.

2. **Later: patch SGLang to preserve caller `input_ids`.**
   Add the shared opt-in authoritative-inputs patch described in
   [`2026-05-28-sglang-input-ids-authoritative-patch.md`](./2026-05-28-sglang-input-ids-authoritative-patch.md).
   SGLang would still process raw images itself, but before inference it would
   assert that its clean processor-derived prompt ids exactly match Turnstile's
   caller-provided ids. If they match, SGLang uses Turnstile's ids for inference;
   if they do not match, the request fails loudly.

   This eliminates silent prompt-token drift. It does not eliminate visual-side
   drift: `pixel_values`, `image_grid_thw`, M-RoPE metadata, image ordering,
   resizing, normalization, and processor-version differences are still computed
   independently by SGLang.

3. **Later later: contribute processed tensor support to SGLang HTTP.**
   Add a tensor-safe HTTP path for processed multimodal inputs so Turnstile can
   send prompt ids plus the processed image tensors/metadata it already computed.
   With SGLang's preprocessed-input fast path, SGLang can then preserve
   Turnstile's prompt ids and use Turnstile's processed multimodal data, closing
   both the prompt-token drift surface and the visual-tensor drift surface.
