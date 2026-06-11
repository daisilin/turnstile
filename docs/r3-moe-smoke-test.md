# Manual R3 MoE Smoke Test

R3 capture is disabled by default and is not part of CI. To verify it locally
against a real MoE model, start SGLang with routing support, start Turnstile
with routing capture enabled, then run the ignored e2e test.

The CPU-only Xeon image currently needs the in-container `pin_memory=False`
patch below because SGLang's routed-expert capturer otherwise tries to allocate
pinned host memory, which requires an accelerator backend. GPU deployments
should not need that patch.

```bash
docker run --rm --name turnstile-r3-sglang \
  -p 30000:30000 \
  -v sglang-hf-cache:/root/.cache/huggingface \
  --entrypoint /bin/bash \
  lmsysorg/sglang:v0.5.10.post1-xeon \
  -lc "/opt/.venv/bin/python - <<'PY'
from pathlib import Path
p = Path('/opt/.venv/lib/python3.12/site-packages/sglang/srt/layers/moe/routed_experts_capturer.py')
p.write_text(p.read_text().replace('pin_memory=True,', 'pin_memory=False,'))
PY
/opt/.venv/bin/python -m sglang.launch_server \
    --model-path Qwen/Qwen1.5-MoE-A2.7B-Chat \
    --host 0.0.0.0 \
    --port 30000 \
    --disable-overlap-schedule \
    --enable-return-routed-experts \
    --max-total-tokens 4096"

MODEL_NAME=Qwen/Qwen1.5-MoE-A2.7B-Chat \
BACKEND_URL=http://localhost:30000 \
TURNSTILE_RETURN_ROUTED_EXPERTS=true \
TURNSTILE_LISTEN_ADDR=0.0.0.0:8082 \
cargo run -p turnstile-core

TURNSTILE_RETURN_ROUTED_EXPERTS=true \
MODEL_NAME=Qwen/Qwen1.5-MoE-A2.7B-Chat \
TURNSTILE_URL=http://localhost:8082 \
cargo test --manifest-path tests/e2e/Cargo.toml --test r3_moe -- --ignored --nocapture
```
