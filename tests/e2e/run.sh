#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
COMPOSE_FILE="$SCRIPT_DIR/docker-compose.yml"

do_down() {
    docker compose -f "$COMPOSE_FILE" down
}

do_up() {
    echo "==> Starting sglang..."
    docker compose -f "$COMPOSE_FILE" up -d --wait
    echo "==> sglang is healthy."
}

case "${1:-run}" in
    --up)
        do_up
        echo "sglang is running. Iterate with:"
        echo "  cargo test --manifest-path tests/e2e/Cargo.toml --test sglang"
        echo "  cargo test --manifest-path tests/e2e/Cargo.toml --test turnstile"
        exit 0
        ;;
    --down)
        do_down
        exit 0
        ;;
    run|"")
        ;;
    *)
        echo "Usage: $0 [--up|--down]" >&2
        exit 1
        ;;
esac

do_up

echo "==> Running e2e tests..."
cargo test --manifest-path "$SCRIPT_DIR/Cargo.toml" --test sglang -- --nocapture

EXIT_CODE=$?

do_down

exit "$EXIT_CODE"
