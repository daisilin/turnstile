#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
COMPOSE_FILE="$SCRIPT_DIR/docker-compose.yml"
PID_FILE="$SCRIPT_DIR/.turnstile.pid"
LOG_FILE="$SCRIPT_DIR/.turnstile.log"
SGLANG_SERVICE="${SGLANG_SERVICE:-}"
E2E_MODEL_NAME="${E2E_MODEL_NAME:-}"
SGLANG_HOST_PORT="${SGLANG_HOST_PORT:-}"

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
        echo "==> turnstile logs (last 200 lines):"
        tail -200 "$LOG_FILE" 2>/dev/null || true
        echo "==> sglang logs (last 500 lines):"
        docker compose -f "$COMPOSE_FILE" logs --tail=500 2>/dev/null || true
    fi
    docker compose -f "$COMPOSE_FILE" down
}

do_up() {
    echo "==> Starting ${SGLANG_SERVICE}..."
    docker compose -f "$COMPOSE_FILE" up -d "$SGLANG_SERVICE"

    echo "==> Waiting for ${SGLANG_SERVICE} to become healthy..."
    for i in $(seq 1 120); do
        if curl -sf "http://localhost:${SGLANG_HOST_PORT}/health" >/dev/null 2>&1; then
            echo "==> ${SGLANG_SERVICE} is healthy."
            return
        fi
        if (( i % 12 == 0 )); then
            echo "==> ${SGLANG_SERVICE} is still starting; recent logs:"
            docker compose -f "$COMPOSE_FILE" logs --tail=80 "$SGLANG_SERVICE" || true
        fi
        sleep 5
    done

    echo "==> ERROR: sglang did not become healthy within 600s"
    docker compose -f "$COMPOSE_FILE" logs --tail=200 "$SGLANG_SERVICE" || true
    exit 1
}

start_turnstile() {
    echo "==> Building turnstile..."
    cargo build -p turnstile-core --manifest-path "$REPO_ROOT/Cargo.toml"

    local listen_addr="${TURNSTILE_LISTEN_ADDR:-0.0.0.0:8080}"
    local port="${listen_addr##*:}"
    local python_bin="${PYO3_PYTHON:-python3}"
    local python_lib_dir
    python_lib_dir="$("$python_bin" -c 'import sysconfig; print(sysconfig.get_config_var("LIBDIR") or "")')"
    local python_site_dir
    python_site_dir="$("$python_bin" -c 'import sysconfig; print(sysconfig.get_paths().get("purelib") or "")')"
    local binary_ld_library_path="${LD_LIBRARY_PATH:-}"
    if [[ -n "$python_lib_dir" ]]; then
        if [[ -n "$binary_ld_library_path" ]]; then
            binary_ld_library_path="${python_lib_dir}:${binary_ld_library_path}"
        else
            binary_ld_library_path="$python_lib_dir"
        fi
    fi
    local binary_python_path="${PYTHONPATH:-}"
    if [[ -n "$python_site_dir" ]]; then
        if [[ -n "$binary_python_path" ]]; then
            binary_python_path="${python_site_dir}:${binary_python_path}"
        else
            binary_python_path="$python_site_dir"
        fi
    fi

    echo "==> Starting turnstile..."
    setsid env MODEL_NAME="$E2E_MODEL_NAME" BACKEND_URL="http://localhost:${SGLANG_HOST_PORT}" TURNSTILE_LISTEN_ADDR="$listen_addr" LD_LIBRARY_PATH="$binary_ld_library_path" PYTHONPATH="$binary_python_path" "$REPO_ROOT/target/debug/turnstile-core" > "$LOG_FILE" 2>&1 < /dev/null &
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

run_multimodal_e2e() {
    echo "==> Running multimodal Rust e2e tests..."
    cargo test --manifest-path "$SCRIPT_DIR/Cargo.toml" --test multimodal -- --ignored --nocapture --test-threads=1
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
        if [[ -z "$SGLANG_SERVICE" ]]; then
            SGLANG_SERVICE="sglang"
        fi
        if [[ -z "$E2E_MODEL_NAME" ]]; then
            E2E_MODEL_NAME="Qwen/Qwen2.5-0.5B-Instruct"
        fi
        if [[ -z "$SGLANG_HOST_PORT" ]]; then
            SGLANG_HOST_PORT="${SGLANG_PORT:-30000}"
        fi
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
    --multimodal|multimodal)
        mode="multimodal"
        if [[ -z "$SGLANG_SERVICE" ]]; then
            SGLANG_SERVICE="sglang-vlm"
        fi
        if [[ -z "$E2E_MODEL_NAME" ]]; then
            E2E_MODEL_NAME="${SGLANG_VLM_MODEL:-Qwen/Qwen3-VL-2B-Instruct}"
        fi
        if [[ -z "$SGLANG_HOST_PORT" ]]; then
            SGLANG_HOST_PORT="${SGLANG_VLM_PORT:-30001}"
        fi
        ;;
    run|"")
        mode="run"
        ;;
    *)
        echo "Usage: $0 [--up|--down|--rust|--python|--multimodal]" >&2
        exit 1
        ;;
esac

if [[ -z "$SGLANG_SERVICE" ]]; then
    SGLANG_SERVICE="sglang"
fi
if [[ -z "$E2E_MODEL_NAME" ]]; then
    E2E_MODEL_NAME="Qwen/Qwen2.5-0.5B-Instruct"
fi
if [[ -z "$SGLANG_HOST_PORT" ]]; then
    SGLANG_HOST_PORT="${SGLANG_PORT:-30000}"
fi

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
    multimodal)
        do_up
        start_turnstile
        run_multimodal_e2e
        ;;
esac
