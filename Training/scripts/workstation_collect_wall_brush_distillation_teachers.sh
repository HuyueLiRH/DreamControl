#!/usr/bin/env bash
set -euo pipefail

source /project/huyue/src/DreamControl/scripts/workstation_wall_brush_env.sh
cd "$DREAMCONTROL_ROOT/Training"

OUTPUT_DIR="${1:-/project/huyue/logs/wall_brush/distillation/teachers_20260710}"
DISTILL_STRIDE="${DISTILL_STRIDE:-2}"
HORIZONTAL_TASK="Isaac-Motion-Tracking-Wall-Brush-NoWallCollision-DreamControl-KimodoFingertipVelocityMatchedAntiJitter-v0"
VERTICAL_TASK="Isaac-Motion-Tracking-Vertical-Wall-Brush-NoWallCollision-DreamControl-KimodoFingertipVelocityMatchedAntiJitter-v0"
HORIZONTAL_PRIOR="${HORIZONTAL_PRIOR:-/project/huyue/src/TrajGen/sample/Wall_Brush_102_Accepted_20260625/wall_brush_102_prior_references_dreamcontrol_staged250_visual_source_v1.npz}"
VERTICAL_PRIOR="${VERTICAL_PRIOR:-/project/huyue/src/TrajGen/sample/Wall_Brush_OneColumn_108_20260630/wall_brush_one_column_108_prior_references_dreamcontrol_staged250_visual_source_v1.npz}"
HORIZONTAL_CHECKPOINT="${HORIZONTAL_CHECKPOINT:-/project/huyue/src/DreamControl/Training/logs/rsl_rl/g1/2026-06-26_13-13-53-Wall-Brush-NoWallCollision-DreamControl-KimodoFingertipVelocityMatchedAntiJitter-a_accepted102_velocitymatched_fromscratch_8192env_20000iter_20260626/model_19999.pt}"
VERTICAL_CHECKPOINT="${VERTICAL_CHECKPOINT:-/project/huyue/src/DreamControl/Training/logs/rsl_rl/g1/2026-07-07_11-04-42-Vertical-Wall-Brush-NoWallCollision-DreamControl-KimodoFingertipVelocityMatchedAntiJitter-a_vertical_wall_brush_onecolumn108_model19999_continue10000_jittertrend_20260707/model_29998.pt}"
KIMODO_G1SKEL34_USD="${KIMODO_G1SKEL34_USD:-$DREAMCONTROL_ROOT/Training/HumanoidVerse/humanoidverse/data/robots/g1/g1_kimodo_g1skel34_robot_only_collision_attached_single_articulation.usd}"

export KIMODO_G1SKEL34_USD
mkdir -p "$OUTPUT_DIR"

TERM=xterm python scripts/reinforcement_learning/rsl_rl/eval_wall_brush_policy_102prior.py \
  --task "$HORIZONTAL_TASK" \
  --headless \
  --device cuda:0 \
  --seed 7 \
  --num_envs 102 \
  --num_steps 500 \
  --brush_link right_wrist_yaw_link \
  --brush_tip_mode kimodo_local_fingertip \
  --checkpoint "$HORIZONTAL_CHECKPOINT" \
  --output "$OUTPUT_DIR/horizontal_teacher_eval.json" \
  --distill_dataset_output "$OUTPUT_DIR/horizontal_teacher.pt" \
  --distill_axis horizontal \
  --distill_stride "$DISTILL_STRIDE" \
  env.episode_length_s=10.0 \
  env.ref_motions_path="$HORIZONTAL_PRIOR"

TERM=xterm python scripts/reinforcement_learning/rsl_rl/eval_wall_brush_policy_102prior.py \
  --task "$VERTICAL_TASK" \
  --headless \
  --device cuda:0 \
  --seed 7 \
  --num_envs 108 \
  --num_steps 500 \
  --brush_link right_wrist_yaw_link \
  --brush_tip_mode kimodo_local_fingertip \
  --checkpoint "$VERTICAL_CHECKPOINT" \
  --output "$OUTPUT_DIR/vertical_teacher_eval.json" \
  --distill_dataset_output "$OUTPUT_DIR/vertical_teacher.pt" \
  --distill_axis vertical \
  --distill_stride "$DISTILL_STRIDE" \
  env.episode_length_s=10.0 \
  env.ref_motions_path="$VERTICAL_PRIOR"

echo "[INFO] Teacher datasets: $OUTPUT_DIR"
