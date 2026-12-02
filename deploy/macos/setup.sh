#!/usr/bin/env bash
# Install the Apple service once. Model downloads are explicitly requested.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
usage() {
    echo "Usage: bash deploy/macos/setup.sh [--download en|cn]"
    echo "Set PYTHON to a native CPython 3.12 executable and LUMINE_MODEL_PATH to override the model directory."
}
language=""
if [[ "$#" == 1 && ( "$1" == "--help" || "$1" == "-h" ) ]]; then
    usage
    exit 0
elif [[ "$#" == 2 && "$1" == "--download" && ( "$2" == "en" || "$2" == "cn" ) ]]; then
    language="$2"
elif [[ "$#" != 0 ]]; then
    usage >&2
    exit 2
fi

if [[ "$(uname -s)" != Darwin || "$(uname -m)" != arm64 ]]; then
    echo "Run setup in a native arm64 terminal on the Mac." >&2
    exit 1
fi
venv_python="$here/.venv/bin/python"
if [[ ! -x "$venv_python" ]]; then
    "${PYTHON:-python3.12}" -m venv "$here/.venv"
fi
"$venv_python" - <<'PY'
import platform
import sys

if sys.version_info[:2] != (3, 12) or platform.machine() != "arm64":
    sys.exit("Use native arm64 CPython 3.12. Move a mismatched deploy/macos/.venv aside before rerunning setup.")
if int(platform.mac_ver()[0].split(".")[0]) < 15:
    sys.exit("The pinned Apple environment targets macOS 15 or later.")
PY
# CPython 3.12 can bundle pip 25.0.1, whose marker evaluator rejects
# mlx-audio's "stt" extra before it can install the pinned packages.
"$venv_python" -m pip install --only-binary=:all: "pip==26.3"
"$venv_python" -m pip install --only-binary=:all: -r "$here/requirements.txt"
"$venv_python" -m pip check
HF_HUB_OFFLINE=1 "$venv_python" - <<'PY'
import mlx.core as mx
import mlx_vlm
import starlette
import uvicorn

if not mx.is_available(mx.gpu):
    raise SystemExit("MLX could not open the Metal GPU.")
mx.set_default_device(mx.gpu)
print("Metal result:", (mx.array([2]) * 3).item())
PY

if [[ -n "$language" ]]; then
    if [[ "$language" == en ]]; then
        name=Lumine2-EN
        revision=6bad6ea536dd9464fdc27b0953f494fe3b519bbb
    else
        name=Lumine2
        revision=64536d015fde3c5b519b05b314ada4c64beb646f
    fi
    destination="${LUMINE_MODEL_PATH:-$HOME/models/$name}"
    "$here/.venv/bin/hf" download "LumineResearch/$name" \
        --revision "$revision" --local-dir "$destination"
    echo "Model ready at $destination"
fi
echo "Apple service environment ready."
