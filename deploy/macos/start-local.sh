#!/usr/bin/env bash
# Use an existing 8-bit checkpoint and keep the service on this Mac.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
export LUMINE_MODEL_PATH="${LUMINE_MODEL_PATH:-$HOME/models/Lumine2-8bit}"
exec bash "$here/start.sh" --prepare-next-frame "$@" --host 127.0.0.1
