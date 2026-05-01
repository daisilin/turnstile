FROM python:3.12-slim
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv
COPY --from=turnstile-wheel:local /*.whl /tmp/
COPY tests/e2e/python/requirements.txt /tmp/requirements.txt
RUN uv pip install --system --no-cache /tmp/*.whl -r /tmp/requirements.txt
COPY tests/e2e/python/ /tests/
WORKDIR /tests
ENTRYPOINT ["pytest"]
