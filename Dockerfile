# ShelfLedger server image: the API, the migrations and the housekeeping jobs.
# The camera side (OpenCV, ONNX) is deliberately NOT in here: it runs on the camera computer.
#
# Build:  docker compose build
# Pin the base image by digest (python:3.11-slim@sha256:...) when you deploy for real, and
# rebuild regularly to pick up security fixes.

FROM python:3.11-slim AS build
WORKDIR /src
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir --prefix=/install .

FROM python:3.11-slim
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1
# a fixed, unprivileged user with no login shell and no home folder to write to
RUN useradd --uid 10001 --no-create-home --home-dir /nonexistent --shell /usr/sbin/nologin shelf
COPY --from=build /install /usr/local
WORKDIR /app
COPY alembic.ini ./
COPY infra/migrations ./infra/migrations
USER 10001:10001
EXPOSE 8000
# Inside the container the API listens on every interface; compose publishes it on
# 127.0.0.1 only. Put a TLS proxy in front for anything beyond this machine (docs/deploy.md).
ENV SHELFLEDGER_HOST=0.0.0.0
CMD ["shelfledger-api"]
