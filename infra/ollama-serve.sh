#!/usr/bin/env bash
# Start the native Ollama server with the memory settings from infra/ollama.env.
# If Ollama.app or a brew service is already running, stop it first: the server reads its
# environment at start, so the settings would not apply.
set -euo pipefail
cd "$(dirname "$0")"

command -v ollama >/dev/null 2>&1 || { echo "error: ollama not found (brew install ollama)" >&2; exit 127; }

if curl -fsS --max-time 2 http://127.0.0.1:11434/api/version >/dev/null 2>&1; then
  echo "error: an Ollama server is already listening on 127.0.0.1:11434; stop it first" >&2
  exit 1
fi

set -a
# shellcheck source=infra/ollama.env
. ./ollama.env
set +a

echo "Starting ollama with:"
grep -E '^OLLAMA_' ollama.env | sed 's/^/  /'
exec ollama serve
