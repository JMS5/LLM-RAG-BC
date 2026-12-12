#!/usr/bin/env bash
# Start the RAG lab notebook in WSL (Linux), where Windows Smart App Control
# doesn't block marimo's compiled dependencies.
#
#   From Windows:  wsl -d Ubuntu-24.04 -- bash notebooks/run_lab_wsl.sh [edit|run]
#   Inside WSL:    bash notebooks/run_lab_wsl.sh [edit|run]
#
#   edit (default)  notebook with code, on port 2718
#   run             app view, outputs only, on port 2719
#
# Then open the URL it prints (with the access token) in your Windows browser.
# The Linux virtual environment lives in ~/.venvs/llm-rag-bc, apart from the
# Windows .venv in the project folder.
set -euo pipefail
mode="${1:-edit}"
case "$mode" in
    edit) port=2718 ;;
    run) port=2719 ;;
    *) echo "usage: $0 [edit|run]" >&2; exit 2 ;;
esac

export PATH="$HOME/.local/bin:$PATH"
cd "$(dirname "$0")/.."
export UV_PROJECT_ENVIRONMENT="${UV_PROJECT_ENVIRONMENT:-$HOME/.venvs/llm-rag-bc}"
export UV_LINK_MODE=copy
exec uv run --group notebook marimo "$mode" notebooks/rag_lab.py \
    --headless --host 127.0.0.1 --port "$port"
