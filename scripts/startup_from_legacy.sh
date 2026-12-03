#!/usr/bin/env bash
# Select this as run_shell_script ONLY for WM jobs using the unchanged cloud entry.
set -euo pipefail
export WM_AG_DATA="${WM_AG_DATA:-/opt/huawei/explorer-env/dataset/ag_data}"
default_root="$WM_AG_DATA/code/wmLLM"
if [[ ! -r "$default_root/scripts/wm_env.sh" && -r "$WM_AG_DATA/code/wm/scripts/wm_env.sh" ]]; then
    default_root="$WM_AG_DATA/code/wm"
fi
export WM_ROOT="${WM_ROOT:-$default_root}"
export run_shell_script="${WM_RUN_SHELL_SCRIPT:-$WM_ROOT/scripts/train_fineart.sh}"
if [[ -f "$run_shell_script" && "$(realpath -- "$run_shell_script")" == "$(realpath -- "${BASH_SOURCE[0]}")" ]]; then
    echo '[wm-startup] ERROR: WM_RUN_SHELL_SCRIPT cannot point to the legacy bridge itself' >&2
    exit 1
fi
# The legacy entry unconditionally assigns these. Reset only in this WM child
# process so the WM launcher can choose its network profile and library paths.
# Other variables (rank/master/GPU allocation and custom NCCL settings) survive.
unset GLOO_SOCKET_IFNAME NCCL_SOCKET_IFNAME NCCL_IB_GID_INDEX NCCL_IB_TC
unset NCCL_IB_HCA NCCL_DEBUG NCCL_P2P_LEVEL NCCL_IB_DISABLE NCCL_IBEXT_DISABLE
unset NCCL_TIMEOUT NCCL_P2P_DISABLE NCCL_NET_GDR_LEVEL
exec bash "$WM_ROOT/scripts/startup.sh" "$@"
