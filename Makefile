.PHONY: e2e e2e-up e2e-down test-tokenization regenerate-tokenization-fixtures

e2e:
	./tests/e2e/run.sh

e2e-up:
	./tests/e2e/run.sh --up

e2e-down:
	./tests/e2e/run.sh --down

test-tokenization:
	cd tests/tokenization && uv run --group test pytest

regenerate-tokenization-fixtures:
	cargo run -p turnstile-core --bin regenerate_tokenization_fixtures
