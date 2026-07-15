#!/usr/bin/env bash
set -euo pipefail

source /project/huyue/src/DreamControl/scripts/workstation_wall_brush_env.sh
cd "$DREAMCONTROL_ROOT/Training"

DATASET_DIR="${1:-/project/huyue/logs/wall_brush/distillation/teachers_20260710}"
RUN_NAME="${2:-mixed_clean_commanded_two_teacher_distilled_20260710}"
EPOCHS="${3:-100}"
TEMPLATE_CHECKPOINT="${TEMPLATE_CHECKPOINT:-/project/huyue/src/DreamControl/Training/logs/rsl_rl/g1/2026-06-26_13-13-53-Wall-Brush-NoWallCollision-DreamControl-KimodoFingertipVelocityMatchedAntiJitter-a_accepted102_velocitymatched_fromscratch_8192env_20000iter_20260626/model_19999.pt}"
RUN_DIR="$DREAMCONTROL_ROOT/Training/logs/rsl_rl/g1/$RUN_NAME"

mkdir -p "$RUN_DIR"
python scripts/reinforcement_learning/rsl_rl/train_wall_brush_distilled_student.py \
  --horizontal_dataset "$DATASET_DIR/horizontal_teacher.pt" \
  --vertical_dataset "$DATASET_DIR/vertical_teacher.pt" \
  --template_checkpoint "$TEMPLATE_CHECKPOINT" \
  --output_checkpoint "$RUN_DIR/model_0.pt" \
  --report "$RUN_DIR/distillation_report.json" \
  --device cuda:0 \
  --epochs "$EPOCHS"

echo "[INFO] Distilled run directory: $RUN_DIR"
