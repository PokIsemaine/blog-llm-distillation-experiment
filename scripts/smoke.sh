#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
uv run pytest -q
uv run python -m distill_lab.smoke
