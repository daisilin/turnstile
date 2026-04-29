# Turnstile

## Testing
- Run e2e tests before declaring proxy changes complete. They require Docker (sglang) and take ~30s after first model download.
- Quick start: `make e2e-up` starts sglang + turnstile, then iterate with `cargo test --manifest-path tests/e2e/Cargo.toml --test turnstile -- --nocapture`.
- Full run: `make e2e` (starts sglang, builds+starts turnstile, runs all tests, cleans up).
- Port 8080 may already be in use locally — use `TURNSTILE_LISTEN_ADDR=0.0.0.0:8081` and `TURNSTILE_URL=http://localhost:8081` to override.
- Leave sglang running between iterations (`make e2e-up` / `make e2e-down`) — model load is the slow part.
