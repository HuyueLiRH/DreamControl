#!/usr/bin/env bash
set -euo pipefail

NUM_ENVS="${1:-8192}"
MAX_ITERATIONS="${2:-20000}"
RUN_NAME="${3:-vertical_wall_brush_onecolumn108_velocitymatched_fromscratch_8192env_20000iter}"
RESUME_ACTION_STD="${4:-0.0015}"
EXTRA_ARGS=("${@:5}")

export TASK="${TASK:-Isaac-Motion-Tracking-Vertical-Wall-Brush-NoWallCollision-DreamControl-KimodoFingertipVelocityMatchedAntiJitter-v0}"
export VERTICAL_WALL_BRUSH_PRIOR="${VERTICAL_WALL_BRUSH_PRIOR:-/project/huyue/src/TrajGen/sample/Wall_Brush_OneColumn_108_20260630/wall_brush_one_column_108_prior_references_dreamcontrol_staged250_visual_source_v1.npz}"
export WALL_BRUSH_PRIOR="$VERTICAL_WALL_BRUSH_PRIOR"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

bash "$SCRIPT_DIR/workstation_wall_brush_kimodo_antijitter_train.sh" \
  "$NUM_ENVS" \
  "$MAX_ITERATIONS" \
  "" \
  "" \
  "$RUN_NAME" \
  "$RESUME_ACTION_STD" \
  "${EXTRA_ARGS[@]}"
