#!/usr/bin/env bash
set -euo pipefail

source /project/huyue/src/DreamControl/scripts/workstation_wall_brush_env.sh
cd "$DREAMCONTROL_ROOT/Training"

OUTPUT_DIR="${1:-/project/huyue/logs/wall_brush/distillation/dagger_round1_20260710}"
STUDENT_CHECKPOINT="${STUDENT_CHECKPOINT:-$DREAMCONTROL_ROOT/Training/logs/rsl_rl/g1/mixed_clean_commanded_two_teacher_distilled_epsfixed_20260710/model_0.pt}"
TEACHER_DATASET_DIR="${TEACHER_DATASET_DIR:-/project/huyue/logs/wall_brush/distillation/teachers_clean_20260710}"
HORIZONTAL_CHECKPOINT="${HORIZONTAL_CHECKPOINT:-$DREAMCONTROL_ROOT/Training/logs/rsl_rl/g1/2026-06-26_13-13-53-Wall-Brush-NoWallCollision-DreamControl-KimodoFingertipVelocityMatchedAntiJitter-a_accepted102_velocitymatched_fromscratch_8192env_20000iter_20260626/model_19999.pt}"
VERTICAL_CHECKPOINT="${VERTICAL_CHECKPOINT:-$DREAMCONTROL_ROOT/Training/logs/rsl_rl/g1/2026-07-07_11-04-42-Vertical-Wall-Brush-NoWallCollision-DreamControl-KimodoFingertipVelocityMatchedAntiJitter-a_vertical_wall_brush_onecolumn108_model19999_continue10000_jittertrend_20260707/model_29998.pt}"
TASK="Isaac-Motion-Tracking-Mixed-Clean-Commanded-Wall-Brush-NoWallCollision-DreamControl-KimodoFingertipVelocityMatchedAntiJitter-v0"
MIXED_PRIOR="${MIXED_PRIOR:-/project/huyue/src/TrajGen/sample/Wall_Brush_Mixed_102H_108V_20260708/wall_brush_mixed_102h_108v_prior_references_dreamcontrol_staged250_visual_source_v1.npz}"
KIMODO_G1SKEL34_USD="${KIMODO_G1SKEL34_USD:-$DREAMCONTROL_ROOT/Training/HumanoidVerse/humanoidverse/data/robots/g1/g1_kimodo_g1skel34_robot_only_collision_attached_single_articulation.usd}"

export KIMODO_G1SKEL34_USD
TERM=xterm python scripts/reinforcement_learning/rsl_rl/collect_wall_brush_dagger.py \
  --task "$TASK" \
  --headless \
  --device cuda:0 \
  --seed 7 \
  --num_envs 210 \
  --num_steps 500 \
  --student_checkpoint "$STUDENT_CHECKPOINT" \
  --horizontal_teacher_checkpoint "$HORIZONTAL_CHECKPOINT" \
  --vertical_teacher_checkpoint "$VERTICAL_CHECKPOINT" \
  --base_horizontal_dataset "$TEACHER_DATASET_DIR/horizontal_teacher.pt" \
  --base_vertical_dataset "$TEACHER_DATASET_DIR/vertical_teacher.pt" \
  --output_dir "$OUTPUT_DIR" \
  --teacher_blend 0.25 \
  --stride 2 \
  env.episode_length_s=10.0 \
  env.ref_motions_path="$MIXED_PRIOR"

echo "[INFO] Aggregated DAgger datasets: $OUTPUT_DIR"
