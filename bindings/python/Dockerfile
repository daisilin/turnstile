FROM quay.io/pypa/manylinux_2_28_x86_64 AS builder
ENV PYTHON=/opt/python/cp312-cp312/bin/python
ENV PATH="/root/.cargo/bin:/opt/python/cp312-cp312/bin:${PATH}"
RUN dnf install -y curl openssl-devel pkgconf-pkg-config \
    && dnf clean all
RUN curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y
RUN "${PYTHON}" -m pip install --upgrade pip \
    && "${PYTHON}" -m pip install "maturin[patchelf]"
WORKDIR /src
COPY Cargo.toml Cargo.lock ./
COPY crates/ crates/
COPY bindings/ bindings/
RUN maturin build --release -m bindings/python/Cargo.toml -i "${PYTHON}" --compatibility manylinux_2_28

FROM scratch AS wheel
COPY --from=builder /src/target/wheels/*.whl /
