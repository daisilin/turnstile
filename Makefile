.PHONY: e2e e2e-rust e2e-python e2e-up e2e-down test-tokenization regenerate-tokenization-fixtures

e2e:
	./tests/e2e/run.sh

e2e-rust:
	./tests/e2e/run.sh --rust

e2e-python:
	./tests/e2e/run.sh --python

e2e-up:
	./tests/e2e/run.sh --up

e2e-down:
	./tests/e2e/run.sh --down

test-tokenization:
	cd tests/tokenization && uv run --group test pytest

regenerate-tokenization-fixtures:
	cargo run -p turnstile-core --bin regenerate_tokenization_fixtures
