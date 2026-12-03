#!/usr/bin/env bash
# Deploy to algorithm/ag_algo/startup_wm.sh; preserve the legacy startup.sh.
# No installation on job startup.
set -euo pipefail
startup_file=$(realpath -- "${BASH_SOURCE[0]}")

fail() { printf '[wm-startup] ERROR: %s\n' "$*" >&2; exit 1; }

mode=train
case "${1:-}" in
    --startup-help)
        cat <<'HELP'
Usage: bash startup.sh [training-script arguments...]
       bash startup.sh --startup-check

Defaults:
  work_dir         /opt/huawei/explorer-env/dataset/ag_data/code/ms-swift
  run_shell_script /opt/huawei/explorer-env/dataset/ag_data/code/wmLLM/scripts/train_fineart.sh
  NPROC_PER_NODE   1 (set 8 for an eight-GPU job)

WM_AG_DATA / WM_ROOT / WM_RUNTIME / WM_VENV / SWIFT_DIR may override paths.
WM_NETWORK_PROFILE=auto|cloud|default (auto uses cloud defaults when bond0 exists).
WM_SOCKET_IFNAME may select an interface. Explicit NCCL/GLOO settings take precedence.
For multiple nodes set NNODES, NODE_RANK, MASTER_ADDR and optionally MASTER_PORT.
--startup-check checks the GPU environment without requiring model/training data.
All other arguments are forwarded verbatim to run_shell_script.
HELP
        exit 0 ;;
    --startup-check)
        mode=check
        shift
        [[ $# -eq 0 ]] || fail '--startup-check does not take training arguments' ;;
esac

export WM_AG_DATA="${WM_AG_DATA:-/opt/huawei/explorer-env/dataset/ag_data}"
default_root="$WM_AG_DATA/code/wmLLM"
if [[ ! -r "$default_root/scripts/wm_env.sh" && -r "$WM_AG_DATA/code/wm/scripts/wm_env.sh" ]]; then
    default_root="$WM_AG_DATA/code/wm"
fi
export WM_ROOT="${WM_ROOT:-$default_root}"
[[ -r "$WM_ROOT/scripts/wm_env.sh" ]] || fail "WM environment script not found: $WM_ROOT/scripts/wm_env.sh"
source "$WM_ROOT/scripts/wm_env.sh"
[[ -x "$WM_VENV/bin/python" && -f "$WM_VENV/.wm-ready" ]] || \
    fail "Environment is not ready: $WM_VENV. Run $WM_ROOT/scripts/setup_swift_env.sh first."
[[ -d "$SWIFT_DIR/swift" ]] || fail "Swift source checkout not found: $SWIFT_DIR"

# Prefer this environment's CUDA runtime libraries; retain driver/compat and other
# non-Python paths. Old images inject Python 3.10 torch/cuDNN/TensorRT libraries.
site_packages=$("$WM_VENV/bin/python" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
library_paths=()
for path in "$site_packages/torch/lib" "$site_packages"/nvidia/*/lib; do
    [[ ! -d "$path" ]] || library_paths+=("$path")
done
IFS=: read -r -a inherited_paths <<< "${LD_LIBRARY_PATH:-}"
for path in "${inherited_paths[@]}"; do
    [[ -n "$path" ]] || continue
    case "$path" in
        */site-packages/*|*/dist-packages/*)
            [[ "$path" == "$WM_VENV/"* ]] || continue ;;
    esac
    library_paths+=("$path")
done
export LD_LIBRARY_PATH
LD_LIBRARY_PATH=$(IFS=:; printf '%s' "${library_paths[*]}")

network_profile="${WM_NETWORK_PROFILE:-auto}"
case "$network_profile" in
    auto)
        if [[ -d /sys/class/net/bond0 ]]; then network_profile=cloud; else network_profile=default; fi ;;
    cloud|default) ;;
    *) fail 'WM_NETWORK_PROFILE must be auto, cloud, or default' ;;
esac
interface="${WM_SOCKET_IFNAME:-}"
if [[ -n "$interface" ]]; then
    [[ -d "/sys/class/net/$interface" ]] || fail "Network interface not found: $interface"
elif [[ -d /sys/class/net/bond0 ]]; then
    interface=bond0
elif [[ -d /sys/class/net/eth0 ]]; then
    interface=eth0
fi
if [[ -n "$interface" ]]; then
    export NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-=$interface}"
    export GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-$interface}"
fi
if [[ "$network_profile" == cloud ]]; then
    # Preserve this platform's existing RDMA defaults, allowing per-job overrides.
    export NCCL_IB_GID_INDEX="${NCCL_IB_GID_INDEX:-3}"
    export NCCL_IB_TC="${NCCL_IB_TC:-128}"
    export NCCL_IB_HCA="${NCCL_IB_HCA:-^=mlx5_bond_0}"
    export NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-0}"
    export NCCL_IBEXT_DISABLE="${NCCL_IBEXT_DISABLE:-1}"
fi
# Leave P2P/GDR topology decisions to NCCL unless the job explicitly overrides them.
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
export NPROC_PER_NODE="${NPROC_PER_NODE:-1}"
export NNODES="${NNODES:-1}"
[[ "$NPROC_PER_NODE" =~ ^[1-9][0-9]*$ ]] || fail 'NPROC_PER_NODE must be a positive integer'
[[ "$NNODES" =~ ^[1-9][0-9]*$ ]] || fail 'NNODES must be a positive integer'
if (( NNODES > 1 )); then
    [[ -n "${NODE_RANK:-}" && -n "${MASTER_ADDR:-}" ]] || \
        fail 'Multi-node jobs require an explicit NODE_RANK and MASTER_ADDR on every node'
fi
export NODE_RANK="${NODE_RANK:-0}"
[[ "$NODE_RANK" =~ ^(0|[1-9][0-9]*)$ ]] || fail 'NODE_RANK must be a nonnegative integer'
(( NODE_RANK < NNODES )) || fail 'NODE_RANK must be smaller than NNODES'
export MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
export MASTER_PORT="${MASTER_PORT:-29500}"
[[ "$MASTER_PORT" =~ ^[1-9][0-9]*$ ]] || fail 'MASTER_PORT must be an integer from 1 to 65535'
(( MASTER_PORT <= 65535 )) || fail 'MASTER_PORT must be an integer from 1 to 65535'
export PYTHONUNBUFFERED=1

export work_dir="${work_dir:-$SWIFT_DIR}"
[[ -d "$work_dir" ]] || fail "Working directory not found: $work_dir"
cd -- "$work_dir"
export work_dir="$PWD"
printf '[wm-startup] cwd=%s\n' "$PWD"
printf '[wm-startup] python=%s\n' "$WM_VENV/bin/python"
printf '[wm-startup] network=%s NCCL_SOCKET_IFNAME=%s\n' "$network_profile" "${NCCL_SOCKET_IFNAME:-automatic}"
printf '[wm-startup] NPROC_PER_NODE=%s NNODES=%s NODE_RANK=%s\n' "$NPROC_PER_NODE" "$NNODES" "$NODE_RANK"
if [[ "$mode" == check ]]; then
    exec "$WM_VENV/bin/python" "$WM_ROOT/scripts/check_swift_env.py" --gpu
fi
export run_shell_script="${run_shell_script:-$WM_ROOT/scripts/train_fineart.sh}"
[[ -f "$run_shell_script" && -r "$run_shell_script" ]] || fail "Training script not found: $run_shell_script"
target_script=$(realpath -- "$run_shell_script")
[[ "$target_script" != "$startup_file" ]] || fail 'run_shell_script cannot point to startup.sh itself'
printf '[wm-startup] script=%s\n' "$target_script"
exec bash "$target_script" "$@"
