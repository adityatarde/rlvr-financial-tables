#!/usr/bin/env bash
# One-time environment setup inside WSL2 (Ubuntu). Safe to re-run.
#   bash scripts/setup_wsl.sh
set -euo pipefail

cd "$(dirname "$0")/.."
source scripts/wsl_env.sh

# uv: Python version manager, virtual environments and a lock file in one tool.
# It installs into ~/.local/bin and needs no root access.
if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi
uv --version

# Creates the environment at $UV_PROJECT_ENVIRONMENT with a uv-managed
# Python 3.12, resolves dependencies, writes uv.lock, and installs.
uv sync

uv run python scripts/check_env.py
