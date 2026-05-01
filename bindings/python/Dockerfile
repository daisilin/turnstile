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

FROM scratch AS wheel
COPY --from=builder /src/target/wheels/*.whl /
