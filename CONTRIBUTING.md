# Contributing

Thanks for your interest in contributing to Turnstile. This project is early in
development, so please open an issue before starting large changes, new backend
integrations, public API changes, or substantial documentation rewrites.

## Pull Requests

Keep pull requests focused on one change. Include a short summary, any relevant
context, and the checks you ran.

By submitting a pull request, you confirm that the project can use, modify,
copy, and redistribute your contribution under the terms of its license.

## Development Checks

For Rust changes, run:

```bash
cargo fmt --all -- --check
cargo test -p turnstile-core
cargo clippy -p turnstile-core -- -D warnings
```

For Python client changes, run:

```bash
pip install -e "python/[test]"
pytest python/turnstile/tests/ -v
mypy python/
```

For Python binding changes, run:

```bash
pip install maturin pytest httpx mypy openai
maturin develop --manifest-path bindings/python/Cargo.toml
pytest bindings/python/tests/ -v
mypy --strict tests/e2e/python/
```

For tokenization fixture changes, run:

```bash
make test-tokenization
make validate-tokenization-fixtures
```

For proxy behavior changes, run the e2e tests before marking the work complete:

```bash
make e2e
```

During local iteration, `make e2e-up` starts SGLang and Turnstile and
`make e2e-down` stops them. If port 8080 is already in use, set
`TURNSTILE_LISTEN_ADDR=0.0.0.0:8081` and `TURNSTILE_URL=http://localhost:8081`.

## Security Issues

Do not report security-sensitive issues in public GitHub issues. Follow the
private reporting instructions in `SECURITY.md`.
