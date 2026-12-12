# syntax=docker/dockerfile:1
# Multi-stage slim image for the posttrain-forge serving API.
# Builder installs runtime deps into a venv; runtime copies only the venv
# and the package source, runs as non-root UID 10001.

FROM python:3.12-slim AS builder
ENV PIP_NO_CACHE_DIR=1 \
    PYTHONDONTWRITEBYTECODE=1
WORKDIR /build
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
COPY benchmarks ./benchmarks
RUN pip install --upgrade pip \
 && pip install fastapi "uvicorn[standard]" pydantic prometheus-client \
      numpy pandas scipy scikit-learn lightgbm shap pyyaml mlflow \
 && pip install --no-deps .

FROM python:3.12-slim AS runtime
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:$PATH"
RUN groupadd --gid 10001 appgroup \
 && useradd --uid 10001 --gid appgroup --no-create-home appuser
WORKDIR /app
COPY --from=builder /opt/venv /opt/venv
COPY --from=builder /build/src ./src
COPY --from=builder /build/benchmarks ./benchmarks
COPY pyproject.toml README.md LICENSE ./
USER 10001:10001
EXPOSE 8080
HEALTHCHECK --interval=15s --timeout=5s --start-period=40s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8080/healthz', timeout=3)"
CMD ["uvicorn", "posttrain_forge.api.app:app", "--host", "0.0.0.0", "--port", "8080"]
