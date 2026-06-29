#!/usr/bin/env bash
set -euo pipefail

NUM_ENVS="${1:-8192}"
MAX_ITERATIONS="${2:-20000}"
RUN_NAME="${3:-accepted102_velocitymatched_fromscratch_8192env_20000iter_20260626}"
RESUME_ACTION_STD="${4:-0.0015}"
EXTRA_ARGS=("${@:5}")

export TASK="${TASK:-Isaac-Motion-Tracking-Wall-Brush-NoWallCollision-DreamControl-KimodoFingertipVelocityMatchedAntiJitter-v0}"
export WALL_BRUSH_PRIOR="${WALL_BRUSH_PRIOR:-/project/huyue/src/TrajGen/sample/Wall_Brush_102_Accepted_20260625/wall_brush_102_prior_references_dreamcontrol_staged250_visual_source_v1.npz}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

bash "$SCRIPT_DIR/workstation_wall_brush_kimodo_antijitter_train.sh" \
  "$NUM_ENVS" \
  "$MAX_ITERATIONS" \
  "" \
  "" \
  "$RUN_NAME" \
  "$RESUME_ACTION_STD" \
  "${EXTRA_ARGS[@]}"
