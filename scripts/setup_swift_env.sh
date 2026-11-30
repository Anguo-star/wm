#!/usr/bin/env bash
# One-time installation/rebuild; training does not call this script automatically.
set -euo pipefail
if [[ $# -gt 1 || ( $# -eq 1 && "${1:-}" != --relock ) ]]; then
    echo "Usage: $0 [--relock]" >&2
    exit 2
fi
source "$(dirname -- "${BASH_SOURCE[0]}")/wm_env.sh"
mkdir -p "$WM_RUNTIME"/{bin,python,envs,logs,outputs,data/processed} "$UV_CACHE_DIR"
if ! command -v uv >/dev/null 2>&1; then
    echo 'Install uv first: https://docs.astral.sh/uv/getting-started/installation/' >&2
    exit 1
fi
uv_path=$(command -v uv)
if [[ "$uv_path" != "$WM_RUNTIME/bin/uv" ]]; then
    cp "$uv_path" "$WM_RUNTIME/bin/uv"
fi
python_version=3.11.14
python_name="cpython-${python_version}-linux-x86_64-gnu"
python_dir="$WM_RUNTIME/python/$python_name"
if [[ ! -f "$python_dir/.wm-copy-complete" ]]; then
    # uv's atomic installation locks require hard links, unsupported by this NFS mount.
    # Download locally, then persist the standalone interpreter (including its stdlib).
    stage=$(mktemp -d /tmp/wm-python.XXXXXX)
    trap 'rm -rf -- "$stage"' EXIT
    UV_PYTHON_INSTALL_DIR="$stage/python" uv python install "$python_version" --no-bin
    mkdir -p "$python_dir"
    cp -a "$stage/python/$python_name/." "$python_dir/"
    touch "$python_dir/.wm-copy-complete"
    rm -rf -- "$stage"
    trap - EXIT
fi
if [[ ! -x "$WM_VENV/bin/python" ]]; then
    uv venv --python "$python_dir/bin/python3.11" "$WM_VENV"
fi
rm -f -- "$WM_VENV/.wm-ready"
requirements="$WM_ROOT/environments/swift"
export DS_BUILD_OPS=0
if [[ "${1:-}" == --relock || ! -f "$requirements/requirements.lock" ]]; then
    uv pip compile "$requirements/requirements.in" --python "$WM_VENV/bin/python" \
        --torch-backend cu126 --no-header --output-file "$requirements/requirements.lock"
fi
uv pip sync "$requirements/requirements.lock" --python "$WM_VENV/bin/python" \
    --torch-backend cu126 --link-mode copy
# Editable installation registers the CLI and metadata while importing the working tree.
uv pip install --python "$WM_VENV/bin/python" --no-deps --no-build-isolation -e "$SWIFT_DIR"
"$WM_VENV/bin/python" "$WM_ROOT/scripts/fix_decord_wheel_tag.py"
uv pip check --python "$WM_VENV/bin/python"
source "$WM_ROOT/scripts/wm_env.sh"
python "$WM_ROOT/scripts/check_swift_env.py"
date -u +%FT%TZ > "$WM_VENV/.wm-ready"
echo "Ready. source $WM_ROOT/scripts/wm_env.sh"
