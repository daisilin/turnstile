FROM python:3.12-slim AS builder
RUN apt-get update && apt-get install -y --no-install-recommends \
        curl build-essential pkg-config libssl-dev \
    && rm -rf /var/lib/apt/lists/*
RUN curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y
ENV PATH="/root/.cargo/bin:${PATH}"
RUN pip install maturin[patchelf]
WORKDIR /src
COPY Cargo.toml Cargo.lock ./
COPY crates/ crates/
COPY bindings/ bindings/
RUN maturin build --release -m bindings/python/Cargo.toml -i python3.12

FROM python:3.12-slim
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv
COPY --from=builder /src/target/wheels/*.whl /tmp/
COPY tests/e2e/python/requirements.txt /tmp/requirements.txt
RUN uv pip install --system --no-cache /tmp/*.whl -r /tmp/requirements.txt
COPY tests/e2e/python/ /tests/
WORKDIR /tests
ENTRYPOINT ["pytest"]
