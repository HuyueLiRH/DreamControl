#!/usr/bin/env bash
set -euo pipefail

source /project/huyue/src/DreamControl/scripts/workstation_wall_brush_env.sh
cd "$DREAMCONTROL_ROOT/Training"

CHECKPOINT="${1:?usage: $0 CHECKPOINT SUITE_JSON OUTPUT_DIR}"
SUITE_JSON="${2:?usage: $0 CHECKPOINT SUITE_JSON OUTPUT_DIR}"
OUTPUT_DIR="${3:?usage: $0 CHECKPOINT SUITE_JSON OUTPUT_DIR}"
TASK="Isaac-Motion-Tracking-Mixed-Clean-Commanded-Wall-Brush-NoWallCollision-DreamControl-KimodoFingertipVelocityMatchedAntiJitter-v0"
KIMODO_G1SKEL34_USD="${KIMODO_G1SKEL34_USD:-$DREAMCONTROL_ROOT/Training/HumanoidVerse/humanoidverse/data/robots/g1/g1_kimodo_g1skel34_robot_only_collision_attached_single_articulation.usd}"

export KIMODO_G1SKEL34_USD
mkdir -p "$OUTPUT_DIR"

if [[ ! -f "$OUTPUT_DIR/run_manifest.json" ]]; then
  shopt -s nullglob
  existing_results=("$OUTPUT_DIR"/*.json)
  shopt -u nullglob
  if [[ "${#existing_results[@]}" -gt 0 ]]; then
    echo "[ERROR] Refusing to attach a new manifest to existing sequence results: $OUTPUT_DIR" >&2
    exit 2
  fi
fi

python - "$CHECKPOINT" "$SUITE_JSON" "$OUTPUT_DIR/run_manifest.json" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

checkpoint, suite_path, manifest_path = map(Path, sys.argv[1:])
suite = json.loads(suite_path.read_text(encoding="utf-8"))
prior_path = Path(suite["prior_file"])

def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

payload = {
    "checkpoint": str(checkpoint.resolve()),
    "checkpoint_sha256": sha256(checkpoint),
    "suite": str(suite_path.resolve()),
    "suite_sha256": sha256(suite_path),
    "prior_file": str(prior_path.resolve()),
    "prior_sha256": sha256(prior_path),
    "sequence_count": len(suite["sequences"]),
    "task": "Isaac-Motion-Tracking-Mixed-Clean-Commanded-Wall-Brush-NoWallCollision-DreamControl-KimodoFingertipVelocityMatchedAntiJitter-v0",
    "seed": 7,
    "steps_per_stroke": 499,
    "horizontal_count": int(suite["horizontal_count"]),
    "observation_corruption": False,
    "policy_mode": "deterministic",
}
if manifest_path.exists():
    existing = json.loads(manifest_path.read_text(encoding="utf-8"))
    if existing != payload:
        raise ValueError("sequence output directory belongs to a different checkpoint or suite")
else:
    manifest_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
PY

python - "$SUITE_JSON" <<'PY' |
import json
import sys

payload = json.load(open(sys.argv[1], encoding="utf-8"))
for sequence in payload["sequences"]:
    ids = ",".join(str(value) for value in sequence["prior_ids"])
    print(f"{sequence['name']}\t{ids}")
PY
while IFS=$'\t' read -r name prior_ids; do
  output="$OUTPUT_DIR/$name.json"
  if [[ -f "$output" ]]; then
    python - "$output" "$CHECKPOINT" "$SUITE_JSON" "$prior_ids" <<'PY'
import json
import sys
from pathlib import Path

output, checkpoint, suite_path, prior_ids = sys.argv[1:]
result = json.load(open(output, encoding="utf-8"))
suite = json.load(open(suite_path, encoding="utf-8"))
expected_ids = [int(value) for value in prior_ids.split(",")]
if Path(result["checkpoint"]).resolve() != Path(checkpoint).resolve():
    raise ValueError(f"stale sequence checkpoint identity: {output}")
if Path(result["prior_file"]).resolve() != Path(suite["prior_file"]).resolve():
    raise ValueError(f"stale sequence prior identity: {output}")
if result["prior_ids"] != expected_ids:
    raise ValueError(f"stale sequence prior IDs: {output}")
if len(result["segments"]) != len(expected_ids):
    raise ValueError(f"sequence segment count mismatch: {output}")
for key, expected in {
    "task": "Isaac-Motion-Tracking-Mixed-Clean-Commanded-Wall-Brush-NoWallCollision-DreamControl-KimodoFingertipVelocityMatchedAntiJitter-v0",
    "seed": 7,
    "steps_per_stroke": 499,
    "horizontal_count": int(suite["horizontal_count"]),
    "observation_corruption": False,
    "policy_mode": "deterministic",
}.items():
    if result.get(key) != expected:
        raise ValueError(f"sequence protocol mismatch for {key}: {output}")
PY
    echo "[SKIP verified] $output"
    continue
  fi
  prior_file="$(
    python -c 'import json,sys; print(json.load(open(sys.argv[1]))["prior_file"])' "$SUITE_JSON"
  )"
  horizontal_count="$(
    python -c 'import json,sys; print(json.load(open(sys.argv[1]))["horizontal_count"])' "$SUITE_JSON"
  )"
  python scripts/reinforcement_learning/rsl_rl/eval_wall_brush_policy_sequence.py \
    --task "$TASK" \
    --headless \
    --device cuda:0 \
    --seed 7 \
    --checkpoint "$CHECKPOINT" \
    --prior_file "$prior_file" \
    --prior_ids "$prior_ids" \
    --horizontal_count "$horizontal_count" \
    --steps_per_stroke 499 \
    --output "$output" \
    >"$OUTPUT_DIR/$name.log" 2>&1
done

python scripts/analysis/summarize_wall_brush_sequence_suite.py \
  --suite "$SUITE_JSON" \
  --results_dir "$OUTPUT_DIR"

echo "[INFO] Sequence-suite summary: $OUTPUT_DIR/summary.json"
