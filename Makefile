.PHONY: e2e e2e-up e2e-down

e2e:
	./tests/e2e/run.sh

e2e-up:
	./tests/e2e/run.sh --up

e2e-down:
	./tests/e2e/run.sh --down
