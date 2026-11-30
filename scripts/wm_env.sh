#!/usr/bin/env bash
# Source this file; paths can be overridden before sourcing.
export WM_ROOT="${WM_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)}"
export WM_AG_DATA="${WM_AG_DATA:-$(cd -- "$WM_ROOT/../.." && pwd -P)}"
export WM_RUNTIME="${WM_RUNTIME:-$WM_AG_DATA/wm_runtime}"
export WM_VENV="${WM_VENV:-$WM_RUNTIME/envs/swift-py311}"
export SWIFT_DIR="${SWIFT_DIR:-$WM_AG_DATA/code/ms-swift}"
export WM_DATA_ROOT="${WM_DATA_ROOT:-$(dirname -- "$WM_AG_DATA")/wm_share/data}"
# This shared filesystem does not support hard links, including uv cache locks.
export UV_CACHE_DIR="${UV_CACHE_DIR:-/tmp/wm-uv-cache-${UID}}"
export UV_LINK_MODE=copy
export UV_PYTHON_INSTALL_DIR="$WM_RUNTIME/python"
export PYTHONNOUSERSITE=1
export PYTHONPYCACHEPREFIX="${PYTHONPYCACHEPREFIX:-/tmp/wm-pycache-${UID}}"
export HF_HOME="${HF_HOME:-$WM_RUNTIME/cache/huggingface}"
export MODELSCOPE_CACHE="${MODELSCOPE_CACHE:-$WM_RUNTIME/cache/modelscope}"
export TORCH_HOME="${TORCH_HOME:-$WM_RUNTIME/cache/torch}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-/tmp/wm-triton-${UID}}"
export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-/tmp/wm-torch-extensions-${UID}}"
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$SWIFT_DIR${PYTHONPATH:+:$PYTHONPATH}"
export PATH="$WM_RUNTIME/bin:$PATH"
if [[ -x "$WM_VENV/bin/python" ]]; then
    source "$WM_VENV/bin/activate"
fi
