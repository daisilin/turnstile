#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
COMPOSE_FILE="$SCRIPT_DIR/docker-compose.yml"
PID_FILE="$SCRIPT_DIR/.turnstile.pid"
LOG_FILE="$SCRIPT_DIR/.turnstile.log"

cleanup() {
    if [[ -f "$PID_FILE" ]]; then
        kill "$(cat "$PID_FILE")" 2>/dev/null || true
        rm -f "$PID_FILE"
    fi
}

do_down() {
    local exit_code=$?
    cleanup
    if [[ $exit_code -ne 0 ]]; then
        echo "==> sglang logs (last 500 lines):"
        docker compose -f "$COMPOSE_FILE" logs --tail=500 2>/dev/null || true
    fi
    docker compose -f "$COMPOSE_FILE" down
}

do_up() {
    echo "==> Starting sglang..."
    docker compose -f "$COMPOSE_FILE" up -d sglang

    docker compose -f "$COMPOSE_FILE" logs --follow sglang &
    local logs_pid=$!

    echo "==> Waiting for sglang to become healthy..."
    for i in $(seq 1 120); do
        if curl -sf http://localhost:${SGLANG_PORT:-30000}/health >/dev/null 2>&1; then
            kill "$logs_pid" 2>/dev/null || true
            wait "$logs_pid" 2>/dev/null || true
            echo "==> sglang is healthy."
            return
        fi
        sleep 5
    done

    kill "$logs_pid" 2>/dev/null || true
    wait "$logs_pid" 2>/dev/null || true
    echo "==> ERROR: sglang did not become healthy within 600s"
    exit 1
}

start_turnstile() {
    echo "==> Building turnstile..."
    cargo build -p turnstile-core --manifest-path "$REPO_ROOT/Cargo.toml"

    local listen_addr="${TURNSTILE_LISTEN_ADDR:-0.0.0.0:8080}"
    local port="${listen_addr##*:}"

    echo "==> Starting turnstile..."
    setsid env MODEL_NAME="Qwen/Qwen2.5-0.5B-Instruct" BACKEND_URL="http://localhost:${SGLANG_PORT:-30000}" TURNSTILE_LISTEN_ADDR="$listen_addr" "$REPO_ROOT/target/debug/turnstile-core" > "$LOG_FILE" 2>&1 < /dev/null &
    echo $! > "$PID_FILE"

    for i in $(seq 1 30); do
        if curl -sf "http://localhost:${port}/health" >/dev/null 2>&1; then
            echo "==> turnstile is healthy."
            return
        fi
        sleep 0.5
    done
    echo "==> WARNING: turnstile did not become healthy within 15s"
    tail -50 "$LOG_FILE" 2>/dev/null || true
}

run_rust_e2e() {
    echo "==> Running Rust e2e tests..."
    cargo test --manifest-path "$SCRIPT_DIR/Cargo.toml" -- --nocapture
}

run_python_e2e() {
    echo "==> Building turnstile wheel image..."
    docker build -t turnstile-wheel:local -f "$REPO_ROOT/bindings/python/Dockerfile" --target wheel "$REPO_ROOT"

    echo "==> Running Python e2e tests..."
    docker compose -f "$COMPOSE_FILE" run --rm --build python-e2e
}

mode="${1:-run}"

case "$mode" in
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
    --rust|rust)
        mode="rust"
        ;;
    --python|python)
        mode="python"
        ;;
    run|"")
        mode="run"
        ;;
    *)
        echo "Usage: $0 [--up|--down|--rust|--python]" >&2
        exit 1
        ;;
esac

trap do_down EXIT

case "$mode" in
    run)
        do_up
        start_turnstile
        run_rust_e2e
        run_python_e2e
        ;;
    rust)
        do_up
        start_turnstile
        run_rust_e2e
        ;;
    python)
        do_up
        run_python_e2e
        ;;
esac
