# Multimodal (Image) Support in Turnstile — Design

## TL;DR

We are adding image support to Turnstile by:

1. **Embedding HuggingFace's `AutoProcessor` in Turnstile via PyO3** to perform model-correct image processing (resize, patch math, `<|image_pad|>` expansion).
2. **Returning configurable multimodal payloads** from `get_training_sequences`: processed image data only, or both raw and processed image data. The default is both.

This is the only design we found that is compatible with Turnstile's core constraints (black-box harnesses, token-level capture, model-zoo coverage). The two real forks were:

- **Fork 1:** Where does image processing run — orchestrator, Turnstile (Python), or Turnstile (Rust)?
- **Fork 2:** Does `TrainingSequence` carry processed image data only, or both raw and processed image data?

The rest of this doc explains why those forks exist, what the alternatives looked like, and what we discovered along the way.

Two architectural facts shape every decision below:

1. **The harness is a black box.** Turnstile cannot ask the orchestrator to send anything non-standard. It sees only OAI chat completion requests. So Turnstile cannot ask the harness to pre-tokenize, pre-expand image placeholders, or carry per-image metadata on extension fields.
2. **Turnstile calls SGLang's `/generate` with token-id prompts** (not `text`, not chat completions). Text-only requests send the same ids Turnstile stores. For current raw-image SGLang, Turnstile stores expanded Qwen-VL image-pad ids for training but collapses each image span back to one template-level `<|image_pad|>` in the backend request so SGLang's raw-image processor can expand its own inference prompt.

Today, text works because the HuggingFace `tokenizers` Rust crate exists — `tokenizer.json` loads in pure Rust and `encode()` is bit-exact with Python's `transformers.AutoTokenizer`. That free upstream port is what lets `turnstile-core` stay pure Rust today.

## SGLang compatibility / rollout plan

This design intentionally keeps Turnstile on SGLang `/generate` with
pre-tokenized `input_ids`, but current SGLang multimodal behavior has an
important caveat: when raw `image_data` is present, SGLang re-runs its own
multimodal processor and can replace the caller-provided `input_ids` with the
processor-derived prompt ids. It also does not currently accept Turnstile's
processed image data over HTTP in a tensor-safe way.

The detailed compatibility analysis lives in
[`2026-05-28-sglang-multimodal-compatibility.md`](./2026-05-28-sglang-multimodal-compatibility.md).
The proposed shared SGLang patch design lives in
[`2026-05-28-sglang-input-ids-authoritative-patch.md`](./2026-05-28-sglang-input-ids-authoritative-patch.md).

Current practical plan:

1. **Initial PR: keep SGLang unpatched and prove parity with tests.**
   Turnstile computes expanded `input_ids` plus processed image data for
   training. For the live SGLang request, it sends raw images plus a
   backend-compatible token-id carrier prompt with one image placeholder per
   image occurrence. Tests should include:
   - an exact in-process processor parity test comparing Turnstile's clean prompt
     ids to SGLang's multimodal processor clean prompt ids before scheduler-side
     hash padding;
   - live Qwen3-VL SGLang e2e coverage for `/generate` with raw `image_data`,
     training-sequence materialization, and multi-turn image suffixes;
   - optional HTTP smoke/parity testing using `return_logprob=true` and
     `logprob_start_len=0`. This logprob check can validate text/special-token
     positions, prompt length, image-span position/shape, and response parsing,
     but it is not exact inside image-pad spans.

2. **Later: patch SGLang to preserve caller `input_ids`.**
   Add an opt-in shared tokenizer-manager patch so SGLang computes its clean
   processor-derived prompt ids, asserts they exactly match the caller-provided
   ids, and then uses the caller ids for inference. This removes silent
   prompt-token drift while still leaving duplicated image processing.

3. **Later later: contribute processed image data support to SGLang HTTP.**
   Add a tensor-safe HTTP path for processed multimodal inputs so Turnstile can
   send the prompt ids plus `pixel_values`, `image_grid_thw`, and related
   metadata it already computed. That closes both the prompt-token drift surface
   and the visual-side processed-data drift surface.

## Fork 1: where does image processing run?

### The constraint

For VLM (vision-language model) inference, the LM consumes a token sequence in which each image is represented by N copies of `<|image_pad|>` (or equivalent), where N is determined by the image's `(H, W)`, the model's patch / merge sizes, and the smart-resize bounds. The visual encoder produces N visual embeddings that get spliced into those positions.

For training, Turnstile's stored `tokens` must contain the post-expanded image-pad count that matches the processed image data returned to the trainer. For current raw-image SGLang inference, the backend request must instead be a placeholder carrier: one template-level `<|image_pad|>` per image, plus raw `image_data`, because SGLang decodes the token ids back to text and runs its own processor before inference.

### Why the orchestrator can't do it (the first realization)

Initial framing considered "let the orchestrator pre-expand and send a Turnstile-native request." This is a non-starter:

- Turnstile's value proposition is **black-box harness compatibility**. Claude Code / openclaw send standard OAI chat completions and know nothing about Turnstile. They cannot compute `image_grid_thw`, cannot pre-expand placeholders, cannot send extension fields.
- The orchestrator's only job is to send `{"type": "image_url", "image_url": {"url": "data:image/png;base64,..."}}`.

So expansion has to happen inside Turnstile. The fork is **how Turnstile does it**.

### Option A — PyO3 + HuggingFace `AutoProcessor` (chosen)

Turnstile loads the HF `AutoProcessor` for the configured model at startup. On each request:
1. Decode base64 → PIL images.
2. Render the chat template → text with `<|image_pad|>` placeholders.
3. Call the processor's image processor via PyO3 → gets back processed image data (`pixel_values`, `image_grid_thw`) plus the processor's merge size.
4. Expand `<|image_pad|>` placeholders in Rust using `image_grid_thw / merge_size**2`, then tokenize the expanded prompt with the same Rust tokenizer used by the text-only path.
5. Store the Rust-produced expanded `input_ids` for prefix tracking and training.
6. For current raw-image SGLang, collapse each Qwen-VL image span to one template-level `<|image_pad|>` in the `/generate` backend request and send raw `image_data`.

**Pros:**
- **Rust owns tokenization.** Multimodal now follows the same high-level boundary as text-only: Rust renders and tokenizes the prompt. Python only produces image-derived model inputs and the grid metadata needed for placeholder expansion.
- **Small model-family surface.** For Qwen-VL, the only Rust expansion math is `image_grid_thw / merge_size**2`; the expensive and drift-prone image resize/normalize/patchification path remains delegated to HF.
- **Processed data/token alignment.** Turnstile expands prompt tokens from the same `image_grid_thw` that it stores with `pixel_values`, and fixture tests compare the resulting Rust token ids against HF processor token ids.

**Cons:**
- `turnstile-core` gains a Python interpreter dependency (PyO3 + `transformers` + `torch`).
- Each new VLM family still needs a small Rust prompt-expansion adapter if its placeholder semantics differ from Qwen-VL.
- GIL serialization on concurrent processor calls. Bounded — HF processors release the GIL during numerical ops, and RL rollouts are not latency-sensitive. Mitigation if needed: `tokio::task::spawn_blocking` for processor calls.
- Startup cost: ~5–15s to import transformers and load the processor. Paid once.

### Option B — Rust ports of image processors per model family

Carry a `trait ImageExpander` with one impl per family (`QwenVLExpander`, `LlavaNextExpander`, …). Decode image headers for `(H, W)`, run model-specific math, expand placeholders, ship to SGLang.

**Pros:**
- Pure Rust. No new dependencies.
- Fast.

**Cons:**
- **Per-model code with bit-exactness obligation.** Each new model = a new Rust port that must stay aligned with HF transformers as that library evolves.
- **No upstream equivalent of the `tokenizers` crate exists for image processors.** Where text was free because someone else did the work, here we'd be doing it ourselves.
- **Some processors are not just smart_resize.** LLaVA-NeXT uses anyres tiling (preset grid lookup by aspect ratio); InternVL does dynamic tiling with a max-tile cap; Pixtral has its own scheme. Each is its own thing.
- **Drift risk.** If HF patches a smart_resize edge case in a future version and we don't update Rust, training silently misaligns.
- **Some research VLMs have content-dependent token counts** (adaptive token reduction). Cannot be reimplemented without running the encoder.

**Long-term direction:** Rust-native image processor adapters are still attractive
once the model-family surface is clear. If Turnstile mostly needs to support a
small stable set of VLM families, Rust ports plus strong parity tests against
HF/SGLang would reduce Python/torch dependency weight, startup cost, and GIL
contention. The initial PyO3 path is compatibility-first for Qwen-VL; Option B
is the preferred direction to revisit after the first multimodal path is correct
and the maintenance surface is better understood.

### Option C — Python sidecar process

Turnstile spawns a Python process holding the AutoProcessor and talks to it over IPC. Same correctness as A; preserves "Rust core has no Python."

**Cons:** IPC overhead per request, extra process to manage, no clear benefit over A given Turnstile is already loaded as a Python extension module in practice.

### Why we chose A

The decisive observations:

1. **There is no free pure-Rust image processor.** The reason `turnstile-core` is pure Rust today is that someone else maintained the upstream `tokenizers` Rust crate. For images, choosing pure Rust means **we** take on that role — bit-exact ports, version-tracking against HF transformers, per-model maintenance. That is real ongoing work for a property (no Python in core) that does not appear to be load-bearing for the project today.

2. **Turnstile already runs inside a Python interpreter in practice.** It is loaded as a Python extension module (`bindings/python` exposes `turnstile.Proxy` via PyO3). When Slime imports `turnstile`, there is already a Python interpreter in the process. PyO3-in-PyO3 (Python → Rust → Python) is an idiomatic, well-supported pattern; it does not start a second interpreter, it just acquires the GIL on the existing one.

3. **The bit-exact correctness guarantee is genuinely valuable.** Disagreement between rollout `input_ids` and trainer `pixel_values` on `image_grid_thw` would silently corrupt training — exactly the class of bug that is hardest to detect.

4. **Performance concerns are bounded and standard-pattern-fixable.** GIL contention is real but managed; per-image cost is the same as today (Slime already pays it in `OSSModelAdapter`).

5. **A Cargo feature flag can preserve the standalone-Rust option later.** We are deferring the flag until there is a real non-Python consumer, but the PyO3 processor boundary is isolated enough that adding `cfg(feature = "multimodal")` later is straightforward.

### Key insights

- **Tokenization in Turnstile is pure Rust because the `tokenizers` crate exists** — not because Turnstile's design philosophy forbids Python. This was the reframing that broke the deadlock.
- **The "no Python in core" property is a feature, not a foundational principle.** Once you see the ongoing maintenance cost of preserving it for images, the trade calculus changes.
- **Black-box harness compatibility is non-negotiable.** This kills any design that asks the orchestrator to do work or carry extension fields.

## Fork 2: what does `TrainingSequence` return?

### The constraint

Today's `TrainingSequence` is text-only:

```rust
TrainingSequence {
  tokens: Vec<u32>,
  logprobs: Vec<f64>,
  segment_info: Vec<(bool, usize)>,
  weight_versions: Vec<(usize, String)>,
  routed_experts: Option<String>,
}
```

The orchestrator (Slime today) consumes `tokens` as `input_ids`, `segment_info` as the loss mask, `logprobs` as the rollout-time logprob reference for importance sampling. The trainer (Megatron) ultimately receives `Sample.tokens`, `Sample.loss_mask`, `Sample.rollout_log_probs`.

For multimodal training, the trainer also needs **per-image processed model inputs** — `pixel_values`, `image_grid_thw`, etc. — that align with the post-expanded `input_ids`. Where do those come from?

### Where Slime gets them today (without Turnstile)

In `autonomy/agents/nova_act_agent.py`, `OSSModelAdapter.encode_prompt()` makes a single call to `self.processor(text=..., images=...)`, which produces:

- `input_ids` (post-expanded) — used as the SGLang `/generate` input.
- `pixel_values`, `image_grid_thw` — pinned via `ray.put` and attached to the trajectory as `multimodal_train_inputs` for the trainer.
- The PIL images themselves — encoded to base64 PNG and added as `image_data` to the SGLang request (SGLang re-runs its own image processor internally during sampling).

Note that images are processed twice per request: once by Turnstile (whose `pixel_values` go to the trainer when processed image data is requested) and once inside SGLang during sampling (which always re-processes from raw bytes regardless of what the caller did). This double-processing is unavoidable as long as the trainer wants pre-computed processed image data and SGLang owns its own sampling-time vision encoder. Adding Turnstile does not change this — it just moves the agent-side processing call inside Turnstile.

### The fork

When Turnstile owns the processor (per Fork 1), the fork is what `TrainingSequence` carries:

**Rejected option — raw image data only.** Turnstile returns `tokens` (post-expanded) plus image references / raw bytes. This is not enough for training unless the trainer re-runs the model's image processor itself, which would move the processor-parity problem downstream and make `TrainingSequence` no longer carry the complete model input Turnstile captured.

**Option (i) — processed image data only.** Turnstile returns `tokens` plus `processed_images` (`pixel_values`, `image_grid_thw`, …). No raw bytes.

**Option (ii) — both.** Turnstile returns `tokens` plus `images` (raw bytes, content-addressed) plus `processed_images`. With a mode that can skip raw bytes for memory-sensitive consumers while still preserving the processed data needed for training.

### Cost analysis

Sizes for a Qwen2-VL config (max_pixels ≈ 1M):
- Raw image bytes (typical 512×384 JPEG): 50–500 KB. Large 2K×1K PNG: 1–4 MB. Base64: ×1.33.
- Processed `pixel_values` (fp32): ~520 patches × 1176 floats = **~2.4 MB** for a typical image; **~24 MB** for max-resolution. bf16 halves this.

**Processed image data is 5–25× larger than source bytes.** A 10-image multi-turn conversation in fp32 is hundreds of MB.

### Risks of returning processed image data

1. **Proxy memory pressure.** Turnstile retains conversations until `clear_group`. 1000 concurrent rollouts × 50 MB processed image payloads = 50 GB resident. Manageable but new. Mitigation: make the payload mode explicit, store one raw image byte copy per group/content hash, and release group image refs when training sequences are cleared.
2. **Serialization is fine.** The transport is PyO3 (Rust → Python in-process) using the `numpy` crate's zero-copy bridge — no JSON, no inflation. Cross-machine transport (Ray) is the same pattern Slime uses today for `multimodal_train_inputs`.
3. **dtype lock-in.** Turnstile picks one dtype (probably bf16). Trainers with different needs would have to cast.
4. **Processor-config lock-in.** `min_pixels` / `max_pixels` baked at proxy startup. Per-request overrides are doable but a contract Turnstile would need to expose.
5. **Replay impossibility.** Once you keep only processed image data, you cannot re-derive it with different settings.
6. **Bit-exactness invariant tightens, not loosens.** Turnstile expands `input_ids` from the same `image_grid_thw` that comes with the processed image data, then verifies the Rust-produced token ids against HF processor token ids in fixture tests.

### Why we chose option (ii) — return both by default, with explicit modes

Given (a) Turnstile already has the processor loaded (Fork 1 forces this), (b) raw bytes are cheap to keep alongside processed image data (a few MB, vs. tens of MB for `pixel_values` payloads), and (c) the bit-exactness guarantee is preserved either way:

- The trainer skips re-processing when `processed_images` are requested — preserves the optimization Slime already relies on.
- The orchestrator can still access raw bytes for debugging, reprocessing experiments, or downstream tooling.
- Memory pressure is controlled by the explicit payload mode (matches Slime's existing evaluation/lightweight rollout needs).
- Future flexibility (different dtype, different processor config) does not lose data.

The shape of the new `TrainingSequence` (sketch — final field names TBD in implementation):

```
TrainingSequence {
  // existing fields, unchanged
  tokens, logprobs, segment_info, weight_versions, routed_experts,

  // new
  images: list[TrainingImage]                  // one raw image occurrence per prompt image
  processed_images: list[TrainingProcessedImage] // one processed entry per prompt image
}
```

With a `multimodal_training_payload` mode at proxy construction time:
`processed_image_data_only` or `raw_and_processed_image_data` (default).

## Other implementation decisions / forks

These are smaller forks below the level of the two main decisions, but each has a clear chosen direction.

### Image content-addressing for prefix matching

#### The constraint

Turnstile's prefix-collapsing relies on structural equality of `CanonicalChatMessages` (today defined as `Vec<async_openai::ChatCompletionRequestMessage>`). For text, message equality is cheap. For multi-MB inline base64 images, naive `PartialEq` would compare byte-by-byte every time prefix matching runs — and the conversation tree would carry one full copy of every image per stored conversation.

We need (a) cheap equality, (b) one-copy-per-unique-image storage, and (c) a way to hydrate raw bytes back when forwarding to SGLang or rendering chat templates.

#### Options

**Option 1 — Hash on ingress, store hash inside the existing `async_openai` type.** Keep `CanonicalChatMessages = Vec<async_openai::ChatCompletionRequestMessage>`. On ingress, compute `sha256(image_bytes)` and rewrite the `image_url` field's URL to something like `sha256:abc123...`. The existing structural equality now compares hashes, not bytes. Bytes live in a side-table `HashMap<Sha256, Bytes>`.

**Option 2 — Hash on ingress, cache hash alongside `async_openai` type.** Keep the OAI-shaped canonical form intact (heavy bytes still inline) but cache hashes in some parallel structure to avoid re-hashing on every comparison. Custom `PartialEq` consults the cache.

**Option 3 — Introduce an internal `CanonicalChatMessages` type with first-class image references.** Stop using `async_openai::ChatCompletionRequestMessage` as the canonical form. Define an internal enum:

```rust
pub enum CanonicalContentPart {
    Text(String),
    Image(ImageRef),   // sha256 wrapper
}
```

`async_openai` types are downgraded from "this is our canonical form" to "this is our wire format at the HTTP edge." On ingress, convert OAI messages → internal canonical form (hashing image bytes during the conversion, storing bytes in the side-table). All prefix matching, conversation tree storage, equality, hashing operates on the internal type. Hydration to OAI/SGLang shapes happens at egress.

#### Trade-offs

| | Option 1 (hash inside `image_url`) | Option 2 (parallel cache) | Option 3 (internal type) |
| --- | --- | --- | --- |
| Equality cost | Cheap (hash compare) | Cheap (cache lookup) | Cheap (hash compare) |
| Re-hash avoided | Yes | Requires bookkeeping that survives clones / reconstructions | Yes |
| Type honesty | **Bad** — `image_url` field now holds non-OAI values | OK — types unchanged | **Best** — type system reflects internal semantics |
| Touches existing code | Minimal | Medium (custom `PartialEq`, parallel structure plumbing) | Larger (introduces new type, edge-converter, hydration) |
| Future-proofing | Hack accumulates if more normalization is needed | Limited — still tied to OAI shape | Clean place for further canonicalization (text normalization, alternate ingress formats, future tool-call shapes) |

#### Decision: Option 3 — internal `CanonicalChatMessages` type

Rationale:

- **Type safety.** Today, `async_openai::ChatCompletionRequestMessage` *is* the canonical form by alias. Option 1 silently changes the meaning of one of its fields — any code that touches `image_url` has to know it might hold a sha256 hash instead of a real URL. That kind of "type says one thing, values mean another" overload is a recurring source of bugs.
- **The abstraction was already thin.** Using `Vec<async_openai::Type>` as the canonical form was fine when text was the only modality and OAI was the only input shape. Multimodal forces the issue. Treating ingress as a wire format and the canonical form as ours is the right shape long-term.
- **Pays for adjacent cleanup.** Some current code in `chat.rs` does manual `serde_json::Value` poking on OAI messages (e.g., `flatten_content_parts`). Switching to a typed internal enum lets that code use real match arms instead of JSON dancing — a small win that comes along for free.
- **Cost is bounded.** ~150 LOC for the converter and hydrator. Most existing code that iterates `CanonicalChatMessages` is doing similar JSON-manipulation work today; replacing it with enum matches is a wash or a slight win.

#### Sketch (final shape TBD in implementation)

```rust
pub struct CanonicalChatMessages(Vec<CanonicalMessage>);

pub enum CanonicalMessage {
    System { content: String },
    User { content: Vec<CanonicalContentPart> },
    Assistant { content: String, tool_calls: Vec<CanonicalToolCall> },
    Tool { ... },
}

pub enum CanonicalContentPart {
    Text(String),
    Image(ImageRef),
}

pub struct ImageRef([u8; 32]);  // sha256
```

`ImageStore` (separate from the conversation tree): `HashMap<ImageRef, Bytes>`, ref-counted by conversations. Cleared by group when the group is cleared.

### Slime integration path

The existing `TurnstileStrandsModel` + `StrandsAgent` path extends to multimodal with no fork. Strands' `OpenAIModel.format_request_message_content` already emits standard `{"type": "image_url", "image_url": {"url": "data:..."}}` parts when an agent attaches images. Those flow through Strands → Turnstile's OAI-compatible endpoint → Turnstile's AutoProcessor (Fork 1) → SGLang. End-to-end with no orchestrator awareness of multimodality, which is the whole point.

The only Slime-side change required is in `strands_turnstile_model.py::_turnstile_sequence_to_training_sequence`: extend it to map Turnstile's `images` / `processed_images` fields (per Fork 2) onto `TrainingSequenceData.multimodal_train_inputs`. Two field translations, not a new model class.

Note: today the Turnstile PoC bypasses `NovaActAgent`, with an explicit TODO in `autonomy/agents/__init__.py`. That TODO becomes obsolete with this design — `NovaActAgent`'s reason to exist (model-aware multimodal `encode_prompt`) is exactly what Turnstile is taking over. Multimodal Turnstile rollouts go through `StrandsAgent` like text rollouts do.

### Cargo feature flag layout (deferred — not in first PR)

A `multimodal` Cargo feature on `turnstile-core` could gate the PyO3 + AutoProcessor code paths so that a future standalone Rust binary could opt out and stay pure Rust + text-only. We are **explicitly deferring** this.

Reasons to defer:
- There is no standalone Rust binary today and none planned. Turnstile is only ever loaded via the Python binding, which would always enable the feature anyway.
- Adding a feature gate to code that doesn't have a real opt-out consumer is speculative complexity. We'd be paying ongoing CI/maintenance cost (testing both feature configurations, keeping conditional compilation tidy) for an option no one is asking for.
- The refactor cost to add this later is real but bounded — `cfg(feature = "multimodal")` annotations on the new modules and types — and is straightforwardly mechanical once an actual standalone-binary use case appears.

TODO: revisit when/if a non-Python consumer of `turnstile-core` is on the roadmap. Until then, the multimodal code paths are unconditional.

### Processor-config plumbing (per-request overrides)

HuggingFace processors accept per-image overrides for `min_pixels` / `max_pixels` / similar via `images_kwargs`. v1 will use whatever config is baked into the loaded processor at proxy startup. Out of scope for v1 to expose per-request overrides, but the internal API should not preclude adding them later (e.g., the image-processor call should funnel through one place where extra kwargs could be threaded through if we ever needed to).



## Appendix: things that turned out to matter

- **The `tokenizers` crate is the reason Turnstile is Rust-pure today.** Recognizing this reframed the "Python-in-Turnstile" question from a principled stance to a cost/benefit calculation about per-model maintenance burden.
- **Slime's `OSSModelAdapter` already does in one process exactly what Turnstile-with-PyO3 will do.** This is not an architectural regression — it's the same boundary, just inside Turnstile instead of inside the Slime agent. Net work for Slime stays the same; the win is that Claude Code and openclaw get the same capability without needing to know transformers.
- **The current Turnstile PoC (`TurnstileStrandsModel`) is text-only and bypasses `NovaActAgent`.** There is an explicit TODO in `autonomy/agents/__init__.py` flagging that NovaActAgent isn't wired up. Multimodal Turnstile will need a new Slime-side model class to bridge `NovaActAgent` to a Turnstile-multimodal proxy.
- **SGLang `/generate` with pre-tokenized `input_ids` is non-negotiable for token-level capture.** This is what forces Turnstile to own image expansion. Routing through `/v1/chat/completions` would let SGLang handle expansion internally but would surrender the token-level data Turnstile exists to capture.
