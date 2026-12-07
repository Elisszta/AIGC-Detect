#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if ! command -v uv >/dev/null 2>&1; then
    if [[ ! -x .tools/uv ]]; then
        mkdir -p .tools
        curl -fsSL --retry 3 https://astral.sh/uv/0.9.10/install.sh -o .tools/install-uv.sh
        UV_UNMANAGED_INSTALL="$PWD/.tools" sh .tools/install-uv.sh
    fi
    export PATH="$PWD/.tools:$PATH"
fi
uv sync --locked --python 3.11
if [[ $# -eq 0 ]]; then
    uv run --no-sync python -m track1 run --models linear
    uv run --no-sync python -m track1 check-gpu
    set -- run
fi
exec uv run --no-sync python -m track1 "$@"
