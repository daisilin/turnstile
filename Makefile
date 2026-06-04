.PHONY: e2e e2e-rust e2e-python e2e-multimodal e2e-up e2e-down test-tokenization check-python-licenses regenerate-tokenization-fixtures validate-tokenization-fixtures new-tokenization-fixture

e2e:
	./tests/e2e/run.sh

e2e-rust:
	./tests/e2e/run.sh --rust

e2e-python:
	./tests/e2e/run.sh --python

e2e-multimodal:
	./tests/e2e/run.sh --multimodal

e2e-up:
	./tests/e2e/run.sh --up

e2e-down:
	./tests/e2e/run.sh --down

test-tokenization:
	cd tests/tokenization && uv run --group test pytest

check-python-licenses:
	python scripts/check_python_licenses.py

regenerate-tokenization-fixtures:
	cargo run -p turnstile-core --bin regenerate_tokenization_fixtures -- regenerate

validate-tokenization-fixtures:
	cargo run -p turnstile-core --bin regenerate_tokenization_fixtures -- validate

new-tokenization-fixture:
	test -n "$(CASE)" && test -n "$(FROM)"
	cargo run -p turnstile-core --bin regenerate_tokenization_fixtures -- new --case "$(CASE)" --from "$(FROM)"
