#!/usr/bin/env bash
# Launch the Claude Code proxy (claude-code-server.py via serve_opus.py) wired to
# GLM through an Anthropic-compatible endpoint. See docs/glm-teacher.md (z.ai) or
# docs/green-zone-single-server.md (China-domestic open.bigmodel.cn).
#
# Prereqs: an env file exists (cp from serving/glm.env.example or
#          serving/bigmodel.env.example, fill ANTHROPIC_AUTH_TOKEN) and the
#          `claude` CLI + the drkernel310 python are on this host.
#
#   bash serving/serve_glm.sh                              # sources serving/glm.env
#   ENV_FILE=serving/bigmodel.env bash serving/serve_glm.sh  # green-zone domestic
#
# Override the interpreter / scratch dir via env if needed:
#   PY=/path/to/python3.10 SCRATCH=/tmp/glm_server_scratch bash serving/serve_glm.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

# Which env file to source (default glm.env; set ENV_FILE=serving/bigmodel.env
# for the green-zone domestic setup). Relative paths resolve from the repo root.
ENV_FILE="${ENV_FILE:-$SCRIPT_DIR/glm.env}"
[[ "$ENV_FILE" = /* ]] || ENV_FILE="$REPO_DIR/$ENV_FILE"
if [[ ! -f "$ENV_FILE" ]]; then
  echo "[serve_glm] missing $ENV_FILE — copy serving/glm.env.example and set ANTHROPIC_AUTH_TOKEN" >&2
  exit 1
fi
# shellcheck disable=SC1090
source "$ENV_FILE"

if [[ "${ANTHROPIC_AUTH_TOKEN:-}" == *REPLACE* || -z "${ANTHROPIC_AUTH_TOKEN:-}" ]]; then
  echo "[serve_glm] ANTHROPIC_AUTH_TOKEN is unset/placeholder in $ENV_FILE" >&2
  exit 1
fi

PY="${PY:-/home/yubaifeng/e84381970/envs/drkernel310/bin/python3.10}"
SCRATCH="${SCRATCH:-/tmp/glm_server_scratch}"
mkdir -p "$SCRATCH"

echo "[serve_glm] proxy -> claude --model ${OPUS_MODEL:-glm-5.2} @ ${ANTHROPIC_BASE_URL}"
echo "[serve_glm] effort=${OPUS_EFFORT:-high} listening on ${OPUS_HOST:-127.0.0.1}:${OPUS_PORT:-8001}"

# -u CLAUDE_EFFORT: drop the session's xhigh export so OPUS_EFFORT is authoritative.
cd "$SCRATCH"
exec env -u CLAUDE_EFFORT \
  ANTHROPIC_BASE_URL="$ANTHROPIC_BASE_URL" \
  ANTHROPIC_AUTH_TOKEN="$ANTHROPIC_AUTH_TOKEN" \
  API_TIMEOUT_MS="${API_TIMEOUT_MS:-3000000}" \
  OPUS_HOST="${OPUS_HOST:-127.0.0.1}" \
  OPUS_PORT="${OPUS_PORT:-8001}" \
  OPUS_EFFORT="${OPUS_EFFORT:-high}" \
  "$PY" "$REPO_DIR/distill/serve_opus.py"
