#!/usr/bin/env bash
set -euo pipefail

source /project/huyue/src/DreamControl/scripts/workstation_wall_brush_env.sh
cd "$DREAMCONTROL_ROOT/Training"

CHECKPOINT="${1:?usage: $0 CHECKPOINT OUTPUT_DIR [HELDOUT_FILE]}"
OUTPUT_DIR="${2:?usage: $0 CHECKPOINT OUTPUT_DIR [HELDOUT_FILE]}"
HELDOUT_FILE="${3:-/project/huyue/src/TrajGen/sample/Wall_Brush_Heldout_40_20260723/wall_brush_heldout_20h20v_interpolated_seed20260723_provenance_v2.npz}"
MIXED_PRIOR="${MIXED_PRIOR:-/project/huyue/src/TrajGen/sample/Wall_Brush_Mixed_102H_108V_20260708/wall_brush_mixed_102h_108v_prior_references_dreamcontrol_staged250_visual_source_v1.npz}"
TASK="Isaac-Motion-Tracking-Mixed-Clean-Commanded-Wall-Brush-NoWallCollision-DreamControl-KimodoFingertipVelocityMatchedAntiJitter-v0"
KIMODO_G1SKEL34_USD="${KIMODO_G1SKEL34_USD:-$DREAMCONTROL_ROOT/Training/HumanoidVerse/humanoidverse/data/robots/g1/g1_kimodo_g1skel34_robot_only_collision_attached_single_articulation.usd}"

export KIMODO_G1SKEL34_USD
mkdir -p "$OUTPUT_DIR" "$(dirname "$HELDOUT_FILE")"
if [[ ! -f "$HELDOUT_FILE" ]]; then
  python scripts/build_mixed_wall_brush_heldout_suite.py \
    "$MIXED_PRIOR" \
    "$HELDOUT_FILE" \
    --count_per_axis 20 \
    --seed 20260723
fi

python - "$MIXED_PRIOR" "$HELDOUT_FILE" <<'PY'
import hashlib
import sys

import numpy as np

source_path, heldout_path = sys.argv[1:]
digest = hashlib.sha256()
with open(source_path, "rb") as stream:
    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
        digest.update(chunk)
with np.load(heldout_path, allow_pickle=False) as archive:
    recorded_path = str(np.asarray(archive["heldout_source_path"]).reshape(()))
    recorded_sha = str(np.asarray(archive["heldout_source_sha256"]).reshape(()))
    protocol = str(np.asarray(archive["heldout_protocol"]).reshape(()))
    seed = int(np.asarray(archive["heldout_seed"]).reshape(()))
    motion_count = int(np.asarray(archive["mixed_motion_count"]).reshape(()))
    horizontal_count = int(np.asarray(archive["horizontal_motion_count"]).reshape(()))
    vertical_count = int(np.asarray(archive["vertical_motion_count"]).reshape(()))
    max_corner_weight = float(np.asarray(archive["heldout_max_corner_weight"]).reshape(()))
if recorded_path != str(__import__("pathlib").Path(source_path).resolve()):
    raise ValueError(f"heldout source path mismatch: {recorded_path}")
if recorded_sha != digest.hexdigest():
    raise ValueError("heldout source SHA256 does not match the active mixed prior")
if (protocol, seed, motion_count, horizontal_count, vertical_count) != (
    "target_parameter_interpolation",
    20260723,
    40,
    20,
    20,
):
    raise ValueError("heldout bundle protocol metadata is invalid")
if abs(max_corner_weight - 0.92) > 1.0e-6:
    raise ValueError("heldout max-corner-weight does not match the registered protocol")
PY

if [[ ! -f "$OUTPUT_DIR/run_manifest.json" && -f "$OUTPUT_DIR/eval40.json" ]]; then
  echo "[ERROR] Refusing to attach a new manifest to an existing heldout result: $OUTPUT_DIR" >&2
  exit 2
fi

python - "$CHECKPOINT" "$MIXED_PRIOR" "$HELDOUT_FILE" "$OUTPUT_DIR/run_manifest.json" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

checkpoint, mixed_prior, heldout, manifest_path = map(Path, sys.argv[1:])

def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

payload = {
    "checkpoint": str(checkpoint.resolve()),
    "checkpoint_sha256": sha256(checkpoint),
    "mixed_prior": str(mixed_prior.resolve()),
    "mixed_prior_sha256": sha256(mixed_prior),
    "heldout_file": str(heldout.resolve()),
    "heldout_sha256": sha256(heldout),
    "protocol": "40_motion_target_parameter_interpolation",
    "num_envs": 40,
    "num_steps": 500,
    "observation_corruption": False,
    "action_smoothing_alpha": 1.0,
}
if manifest_path.exists():
    if json.loads(manifest_path.read_text(encoding="utf-8")) != payload:
        raise ValueError("heldout output directory belongs to a different checkpoint or dataset")
else:
    manifest_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
PY

if [[ -f "$OUTPUT_DIR/eval40.json" ]]; then
  python - "$OUTPUT_DIR/eval40.json" "$CHECKPOINT" <<'PY'
import json
import sys
from pathlib import Path

result_path, checkpoint = sys.argv[1:]
result = json.load(open(result_path, encoding="utf-8"))
if Path(result["summary"]["checkpoint"]).resolve() != Path(checkpoint).resolve():
    raise ValueError("heldout result checkpoint identity mismatch")
if len(result["per_prior"]) != 40:
    raise ValueError("heldout result does not contain exactly 40 motions")
PY
  echo "[SKIP verified] $OUTPUT_DIR/eval40.json"
else
  python scripts/reinforcement_learning/rsl_rl/eval_wall_brush_policy_102prior.py \
    --task "$TASK" \
    --headless \
    --device cuda:0 \
    --seed 7 \
    --num_envs 40 \
    --num_steps 500 \
    --observation_noise_scale 0.0 \
    --action_smoothing_alpha 1.0 \
    --brush_link right_wrist_yaw_link \
    --brush_tip_mode kimodo_local_fingertip \
    --checkpoint "$CHECKPOINT" \
    --output "$OUTPUT_DIR/eval40.json" \
    env.episode_length_s=10.0 \
    env.ref_motions_path="$HELDOUT_FILE" \
    env.wall_brush_horizontal_motion_count=20 \
    env.wall_brush_expected_motion_count=40 \
    env.observations.policy.enable_corruption=false \
    >"$OUTPUT_DIR/eval40.log" 2>&1
fi

python - "$OUTPUT_DIR/eval40.json" "$CHECKPOINT" <<'PY'
import json
import sys
from pathlib import Path

result_path, checkpoint = sys.argv[1:]
result = json.load(open(result_path, encoding="utf-8"))
if Path(result["summary"]["checkpoint"]).resolve() != Path(checkpoint).resolve():
    raise ValueError("heldout result checkpoint identity mismatch")
if len(result["per_prior"]) != 40:
    raise ValueError("heldout result does not contain exactly 40 motions")
if sorted(int(row["prior_id"]) for row in result["per_prior"]) != list(range(40)):
    raise ValueError("heldout result prior IDs are not exactly 0..39")
summary = result["summary"]
for key, expected in {
    "task": "Isaac-Motion-Tracking-Mixed-Clean-Commanded-Wall-Brush-NoWallCollision-DreamControl-KimodoFingertipVelocityMatchedAntiJitter-v0",
    "num_steps": 500,
    "action_smoothing_alpha": 1.0,
    "observation_noise_scale": 0.0,
}.items():
    if summary.get(key) != expected:
        raise ValueError(f"heldout evaluation protocol mismatch for {key}")
PY

echo "[INFO] Held-out interpolation eval: $OUTPUT_DIR/eval40.json"
