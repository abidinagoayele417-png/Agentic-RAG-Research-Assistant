#!/usr/bin/env bash

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="/home/abdinago/PythonProjects/RAG_DataScience/.venv/bin/python"

cd "$PROJECT_DIR" || exit 1

if ! command -v ollama >/dev/null 2>&1; then
    echo "Error: Ollama is not installed or not in PATH."
    exit 1
fi

if ! curl -s --max-time 3 http://localhost:11434/api/tags >/dev/null; then
    echo "Error: Ollama is not running. Start Ollama first."
    exit 1
fi

if [ ! -x "$PYTHON" ]; then
    echo "Error: Python environment not found: $PYTHON"
    exit 1
fi

export PYTHONPATH="$PROJECT_DIR"
exec "$PYTHON" -m streamlit run src/app.py
