#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
APP_PORT="${APP_PORT:-8000}"
OLLAMA_MODEL="${OLLAMA_MODEL:-qwen3:8b}"
OLLAMA_HOST="${OLLAMA_HOST:-127.0.0.1:11434}"
OLLAMA_MODELS="${OLLAMA_MODELS:-${PROJECT_DIR}/.ollama/models}"
OLLAMA_NO_CLOUD="${OLLAMA_NO_CLOUD:-1}"
OLLAMA_PID=""

export OLLAMA_HOST OLLAMA_MODELS OLLAMA_MODEL OLLAMA_NO_CLOUD

cleanup() {
  if [[ -n "${OLLAMA_PID}" ]] && kill -0 "${OLLAMA_PID}" 2>/dev/null; then
    kill "${OLLAMA_PID}"
  fi
}
trap cleanup EXIT INT TERM

mkdir -p "${PROJECT_DIR}/.ollama"

if ! curl -fsS "http://${OLLAMA_HOST}/api/tags" >/dev/null 2>&1; then
  ollama serve >"${PROJECT_DIR}/.ollama/ollama.log" 2>&1 &
  OLLAMA_PID=$!
  for _ in {1..30}; do
    curl -fsS "http://${OLLAMA_HOST}/api/tags" >/dev/null 2>&1 && break
    sleep 1
  done
fi

if ! curl -fsS "http://${OLLAMA_HOST}/api/tags" >/dev/null 2>&1; then
  echo "Ollama n'a pas démarré. Consultez .ollama/ollama.log." >&2
  exit 1
fi

if ! ollama list | awk 'NR > 1 {print $1}' | grep -Fxq "${OLLAMA_MODEL}"; then
  echo "Modèle ${OLLAMA_MODEL} absent. Lancez : ollama pull ${OLLAMA_MODEL}" >&2
  exit 1
fi

cd "${PROJECT_DIR}"
"${PROJECT_DIR}/.venv/bin/uvicorn" src.api.main:app --host 127.0.0.1 --port "${APP_PORT}"
