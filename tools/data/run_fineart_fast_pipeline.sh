#!/usr/bin/env bash
# Process an existing prepared manifest. No dataset/model download or SLOW labels.
set -euo pipefail

if (( $# < 4 )); then
  echo "Usage: $0 MANIFEST ASSETS LOCAL_MODEL NEW_OUTPUT_DIR [export options]" >&2
  echo "Export options include --knots, --limit and the three required --max-*-* thresholds." >&2
  exit 2
fi

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo_dir=$(cd -- "$script_dir/../.." && pwd)
wm_runtime=${WM_RUNTIME:-$(cd -- "$repo_dir/../.." && pwd)/wm_runtime}
geometry_python=${WM_GEOMETRY_PYTHON:-$wm_runtime/envs/geometry-py311/bin/python}
swift_python=${WM_SWIFT_PYTHON:-$wm_runtime/envs/swift-py311/bin/python}
robot_profile=${WM_ROBOT_PROFILE:-$repo_dir/configs/robots/fineart_trossen_v1.json}
manifest=$1
assets=$2
local_model=$3
output_dir=$4
shift 4

for flag in "$@"; do
  case "$flag" in
    --manifest|--manifest=*|--assets|--assets=*|--out|--out=*|--robot-profile|--robot-profile=*|--geometry-lock|--geometry-lock=*)
      echo "Use positional paths and WM_ROBOT_PROFILE; reserved export flag: $flag" >&2
      exit 2 ;;
  esac
done

"$geometry_python" "$script_dir/export_fineart_fast_jsonl.py" \
  --manifest "$manifest" --assets "$assets" --out "$output_dir" \
  --robot-profile "$robot_profile" "$@"
"$geometry_python" "$script_dir/check_fineart_action_roundtrip.py" \
  --exports "$output_dir" --manifest "$manifest" --assets "$assets" \
  --robot-profile "$robot_profile" --out "$output_dir/roundtrip_check.json"
"$swift_python" "$script_dir/check_fineart_fast_jsonl.py" \
  --jsonl "$output_dir/candidates.jsonl" --model "$local_model" \
  --robot-profile "$robot_profile" --out "$output_dir/template_check.json"

"$geometry_python" - "$output_dir" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

out = Path(sys.argv[1])
summary = json.loads((out / "summary.json").read_text())
checks = {name: json.loads((out / name).read_text()) for name in
          ("roundtrip_check.json", "template_check.json")}
assert all(check["status"] == "passed" for check in checks.values())
report = {
    "status": "data_path_verified",
    "action_profile": summary["action_profile"],
    "robot_profile_sha256": summary["robot_profile_sha256"],
    "exported": summary["counts"]["exported"],
    "files_sha256": {name: hashlib.sha256((out / name).read_bytes()).hexdigest()
                     for name in ("candidates.jsonl", "roundtrip_check.json", "template_check.json")},
}
(out / "pipeline_complete.json").write_text(json.dumps(report, indent=2) + "\n")
PY
printf 'Validated FAST JSONL: %s/candidates.jsonl\n' "$output_dir"
