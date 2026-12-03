#!/usr/bin/env bash
# Start the local Apple service from any working directory.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
python="$here/.venv/bin/python"
if [[ ! -x "$python" ]]; then
    echo "Install the native Apple environment with bash deploy/macos/setup.sh first." >&2
    exit 1
fi
export PYTHONPATH="$here/../../server"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1
exec "$python" -P -m sash.apple_server \
    --model-path "${LUMINE_MODEL_PATH:-$HOME/models/Lumine2-EN}" \
    "$@"
