# turnstile (Python bindings)

PyO3 bindings for the turnstile proxy server.

## Install from CodeArtifact

```bash
# Authenticate pip (requires AWS credentials with CodeArtifact access)
aws codeartifact login --tool pip --domain turnstile --repository python --region us-east-1

pip install turnstile
```

Each commit to main is published as `0.1.0+<short-hash>` (e.g. `0.1.0+16caf5f`). To pin to a specific commit:

```bash
pip install "turnstile==0.1.0+16caf5f"
```

## Usage

```python
import turnstile

with turnstile.Proxy(backend_url="http://localhost:30000", model="Qwen/Qwen2.5-0.5B-Instruct") as proxy:
    # proxy.addr has the bound host:port
    sequences = proxy.get_training_sequences("group-1")
```

Pass `response_parser="qwen_sglang"` to match SGLang's Qwen non-stream
response parser. The default is `response_parser="qwen_permissive"`.

Enable MoE routed expert capture with `return_routed_experts=True`. Prefer
`routed_experts_mode=turnstile.RoutedExpertsMode.LATEST` or
`turnstile.RoutedExpertsMode.STRICT`; Python bindings require the enum, not raw
strings.

Choose which image payloads are attached to multimodal training sequences with
`multimodal_training_payload`. Pass a `turnstile.MultimodalTrainingPayloadMode`
member (`RAW_IMAGE_DATA_ONLY`, `PROCESSED_IMAGE_DATA_ONLY`, or
`RAW_AND_PROCESSED_IMAGE_DATA`); the Python bindings require the enum, not raw
strings. The default is `RAW_AND_PROCESSED_IMAGE_DATA`.
