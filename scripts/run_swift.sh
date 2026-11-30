#!/usr/bin/env bash
# Generic source-checkout launcher; NPROC_PER_NODE enables torchrun in Swift.
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/wm_env.sh"
if [[ ! -x "$WM_VENV/bin/python" || ! -f "$WM_VENV/.wm-ready" ]]; then
    echo "Environment is not ready: run $WM_ROOT/scripts/setup_swift_env.sh" >&2
    exit 1
fi
if [[ $# -eq 0 ]]; then
    echo "Usage: $0 sft|infer|... [Swift arguments]" >&2
    exit 2
fi
cd -- "$SWIFT_DIR"
exec "$WM_VENV/bin/python" -m swift.cli.main "$@"
