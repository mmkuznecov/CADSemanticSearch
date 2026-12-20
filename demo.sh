#!/bin/sh
# From a clean checkout, install pinned dependencies and run a loopback-only demo.
set -eu
cd "$(dirname "$0")"
uv sync --locked --python 3.12 --extra cad
(cd ui && npm ci --no-audit --no-fund && npm run build)
exec .venv/bin/python -m scripts.demo
