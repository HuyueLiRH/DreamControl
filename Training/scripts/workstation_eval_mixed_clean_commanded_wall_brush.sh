#!/usr/bin/env bash
set -euo pipefail

source /project/huyue/src/DreamControl/scripts/workstation_wall_brush_env.sh
cd "$DREAMCONTROL_ROOT/Training"

CHECKPOINT="${1:?usage: $0 CHECKPOINT [OUTPUT_JSON]}"
OUTPUT_JSON="${2:-/project/huyue/logs/wall_brush/eval/mixed_clean_commanded_distilled_eval210.json}"
TASK="Isaac-Motion-Tracking-Mixed-Clean-Commanded-Wall-Brush-NoWallCollision-DreamControl-KimodoFingertipVelocityMatchedAntiJitter-v0"
MIXED_PRIOR="${MIXED_PRIOR:-/project/huyue/src/TrajGen/sample/Wall_Brush_Mixed_102H_108V_20260708/wall_brush_mixed_102h_108v_prior_references_dreamcontrol_staged250_visual_source_v1.npz}"
KIMODO_G1SKEL34_USD="${KIMODO_G1SKEL34_USD:-$DREAMCONTROL_ROOT/Training/HumanoidVerse/humanoidverse/data/robots/g1/g1_kimodo_g1skel34_robot_only_collision_attached_single_articulation.usd}"

export KIMODO_G1SKEL34_USD
mkdir -p "$(dirname "$OUTPUT_JSON")"
TERM=xterm python scripts/reinforcement_learning/rsl_rl/eval_wall_brush_policy_102prior.py \
  --task "$TASK" \
  --headless \
  --device cuda:0 \
  --seed 7 \
  --num_envs 210 \
  --num_steps 500 \
  --brush_link right_wrist_yaw_link \
  --brush_tip_mode kimodo_local_fingertip \
  --checkpoint "$CHECKPOINT" \
  --output "$OUTPUT_JSON" \
  env.episode_length_s=10.0 \
  env.ref_motions_path="$MIXED_PRIOR"

echo "[INFO] Mixed clean commanded eval: $OUTPUT_JSON"
