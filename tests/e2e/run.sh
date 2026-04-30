#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
COMPOSE_FILE="$SCRIPT_DIR/docker-compose.yml"
PID_FILE="$SCRIPT_DIR/.turnstile.pid"

cleanup() {
    if [[ -f "$PID_FILE" ]]; then
        kill "$(cat "$PID_FILE")" 2>/dev/null || true
        rm -f "$PID_FILE"
    fi
}

do_down() {
    cleanup
    docker compose -f "$COMPOSE_FILE" down
}

do_up() {
    echo "==> Starting sglang..."
    docker compose -f "$COMPOSE_FILE" up -d --wait
    echo "==> sglang is healthy."
}

start_turnstile() {
    echo "==> Building turnstile..."
    cargo build -p turnstile-core --manifest-path "$REPO_ROOT/Cargo.toml"

    echo "==> Starting turnstile..."
    MODEL_NAME="Qwen/Qwen2.5-0.5B-Instruct" BACKEND_URL="http://localhost:30000" "$REPO_ROOT/target/debug/turnstile-core" &
    echo $! > "$PID_FILE"

    for i in $(seq 1 30); do
        if curl -sf http://localhost:8080/health >/dev/null 2>&1; then
            echo "==> turnstile is healthy."
            return
        fi
        sleep 0.5
    done
    echo "==> WARNING: turnstile did not become healthy within 15s"
}

case "${1:-run}" in
    --up)
        do_up
        start_turnstile
        echo "Services are running. Iterate with:"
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

trap do_down EXIT

do_up
start_turnstile

echo "==> Running e2e tests..."
cargo test --manifest-path "$SCRIPT_DIR/Cargo.toml" -- --nocapture

EXIT_CODE=$?

exit "$EXIT_CODE"
