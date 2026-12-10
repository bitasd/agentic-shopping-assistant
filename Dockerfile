# syntax=docker/dockerfile:1
# ^ Parser directive: use the current stable Dockerfile syntax. Must be the very first line.
#
# Two-stage build:
#   builder  -> has uv, resolves and installs dependencies into /app/.venv
#   runtime  -> slim Python + that .venv + our code/data. No uv, no build caches.
#
# Prerequisite: artifacts/ must exist (uv run --extra build python -m recsys.build).
# We build embeddings OUTSIDE the image so torch/sentence-transformers never ship in it.

# ============================================================================ stage 1
# FROM starts a stage from a base image. "slim" = Debian with the minimum to run Python.
# Pinning the minor version (3.12) and Debian release (bookworm) keeps builds reproducible.
# "AS builder" names the stage so the runtime stage can copy from it.
FROM python:3.12-slim-bookworm AS builder

# Copy the uv binaries from uv's official image (a "multi-stage copy" from another image).
# Pinned to the uv version used locally so lockfile handling is identical.
COPY --from=ghcr.io/astral-sh/uv:0.10.10 /uv /uvx /bin/

# ENV sets environment variables for the following steps (and the stage's containers).
#   UV_COMPILE_BYTECODE: pre-compile .pyc files now, so container start-up is faster.
#   UV_LINK_MODE=copy:   copy files into the venv instead of hard-linking from uv's cache
#                        (the cache doesn't exist in the final image).
#   UV_PYTHON_DOWNLOADS=0: use the image's Python; never download another interpreter.
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=0

# WORKDIR creates the directory (if needed) and makes it the cwd for later instructions.
WORKDIR /app

# Copy ONLY the dependency manifests first. This layer (and the install below) is cached
# until pyproject.toml or uv.lock change, so editing Python code doesn't re-install deps.
COPY pyproject.toml uv.lock ./

# Install third-party dependencies only (not our package yet):
#   --frozen               use uv.lock exactly; fail instead of re-resolving
#   --no-dev               skip pytest/ruff (the "dev" dependency group)
#   --no-install-project   our source isn't copied yet; install just the deps
# The optional "build" extra (torch, sentence-transformers) is NOT requested, so it's skipped.
RUN uv sync --frozen --no-dev --no-install-project

# Now copy our source and install the project itself into the venv.
#   --no-editable  install a real copy (not a link back to /app/src), so the runtime stage
#                  only needs the .venv directory.
# README.md is needed because pyproject.toml declares it as the package readme.
COPY README.md ./
COPY src ./src
RUN uv sync --frozen --no-dev --no-editable

# ============================================================================ stage 2
# Start fresh from the same base, so the venv's interpreter path (/usr/local/bin/python3.12)
# is identical. Nothing from stage 1 comes along unless we COPY it explicitly.
FROM python:3.12-slim-bookworm AS runtime

# Create an unprivileged system user with a fixed UID (handy for file-permission policies).
# --no-create-home: the app doesn't need a home directory.
RUN useradd --system --uid 10001 --no-create-home app

WORKDIR /app

# Bring over just the finished virtualenv from the builder stage.
COPY --from=builder /app/.venv /app/.venv

# Data + prebuilt recommender artifacts (small: ~1MB). --chown makes them owned by "app";
# read access would be enough, but explicit ownership avoids surprises.
COPY --chown=app:app data ./data
COPY --chown=app:app artifacts ./artifacts

#   PATH:             put the venv first, so "python" / "uvicorn" resolve to it
#   PYTHONUNBUFFERED: flush logs immediately, so Cloud Logging shows them in real time
#   PYTHONDONTWRITEBYTECODE: don't try to write .pyc at runtime (files are read-only to us)
#   PORT:             default port; Cloud Run overrides it by setting $PORT itself
#   LLM_MODE:         auto = Gemini if GOOGLE_API_KEY is injected, else the offline fake
ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PORT=8080 \
    LLM_MODE=auto

# Everything from here on (including the running container) runs as the non-root user.
USER app

# Documentation only: tells humans/tools which port the app listens on. It doesn't publish
# anything; `docker run -p 8080:8080` or Cloud Run does that.
EXPOSE 8080

# The command the container runs. `sh -c` is needed so ${PORT} gets expanded at start-up.
# `exec` replaces the shell with uvicorn, so uvicorn is PID 1 and receives SIGTERM directly.
# Cloud Run sends SIGTERM before stopping an instance, which allows a graceful shutdown.
# --proxy-headers: trust X-Forwarded-* from Cloud Run's front end (correct client scheme/IP).
CMD ["sh", "-c", "exec uvicorn api.main:app --host 0.0.0.0 --port ${PORT} --proxy-headers --forwarded-allow-ips='*'"]
