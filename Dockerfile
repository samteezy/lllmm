# The minor version is pinned; patch releases arrive with the next build.
ARG PYTHON_IMAGE=python:3.13-slim

FROM ${PYTHON_IMAGE} AS build
RUN pip install --no-cache-dir --root-user-action=ignore uv==0.11.32
ENV UV_PROJECT_ENVIRONMENT=/app/.venv \
    UV_PYTHON_DOWNLOADS=never \
    UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1
WORKDIR /src
# Dependencies first, so that a code change does not install them again.
# uv checks every download against the hashes in uv.lock.
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-install-project --no-cache
COPY README.md LICENSE ./
COPY contracts/openapi.json contracts/
COPY docs/ docs/
COPY src/ src/
RUN uv sync --locked --no-dev --no-editable --no-cache

FROM ${PYTHON_IMAGE}
LABEL org.opencontainers.image.source="https://github.com/samteezy/lllmm" \
      org.opencontainers.image.licenses="GPL-3.0-or-later" \
      org.opencontainers.image.description="Keeps local copies of chosen Hugging Face models."
COPY --from=build /app/.venv /app/.venv
COPY --chmod=0755 docker/entrypoint.sh /usr/local/bin/entrypoint.sh
ENV PATH=/app/.venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    LLLMM_CONFIG_DIR=/config \
    LLLMM_MODELS_DIR=/models \
    LLLMM_PORT=8484 \
    LLLMM_SHARE_PORT=8485
RUN mkdir /config /models
WORKDIR /app
VOLUME ["/config", "/models"]
EXPOSE 8484 8485
# An empty ProxyHandler, so that proxy variables never apply to the check of the app itself.
HEALTHCHECK --interval=30s --timeout=10s --start-period=30s --retries=3 \
    CMD ["python", "-c", "import os, urllib.request as u; u.build_opener(u.ProxyHandler({})).open('http://127.0.0.1:' + os.environ.get('LLLMM_PORT', '8484') + '/api/v1/status', timeout=8)"]
ENTRYPOINT ["/usr/local/bin/entrypoint.sh"]
CMD ["lllmm"]
