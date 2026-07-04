#!/usr/bin/env bash
# One-time setup: install Ollama, pull the 3 models, and verify promptfoo.
set -euo pipefail

echo "==> Checking Ollama..."
if ! command -v ollama >/dev/null 2>&1; then
  echo "Ollama not found. Installing via Homebrew..."
  if command -v brew >/dev/null 2>&1; then
    brew install ollama
  else
    echo "Homebrew not found. Install Ollama from https://ollama.com/download and re-run."
    exit 1
  fi
fi

echo "==> Starting Ollama server (if not already running)..."
if ! curl -s http://localhost:11434/api/tags >/dev/null 2>&1; then
  ollama serve >/tmp/ollama.log 2>&1 &
  sleep 3
fi

echo "==> Pulling models (this can take a while on first run)..."
ollama pull llama3.2:3b
ollama pull qwen2.5:1.5b-instruct
ollama pull phi4-mini

echo "==> Loading ANTHROPIC_API_KEY from .env for the judge..."
if [ -f .env ]; then
  set -a
  # shellcheck disable=SC1091
  . ./.env
  set +a
fi
if [ -z "${ANTHROPIC_API_KEY:-}" ]; then
  echo "WARNING: ANTHROPIC_API_KEY is not set. The Claude judge will fail until you set it in .env"
fi

echo "==> Done. Run the eval with:"
echo "    export \$(grep -v '^#' .env | xargs) && npx promptfoo@latest eval"
echo "Then view results with:"
echo "    npx promptfoo@latest view"
