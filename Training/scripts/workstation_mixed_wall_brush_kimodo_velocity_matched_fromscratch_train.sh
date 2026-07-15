#!/usr/bin/env bash
set -euo pipefail

NUM_ENVS="${1:-8192}"
MAX_ITERATIONS="${2:-20000}"
RUN_NAME="${3:-mixed_wall_brush_102h108v_velocitymatched_fromscratch_8192env_20000iter}"
RESUME_ACTION_STD="${4:-0.0015}"
EXTRA_ARGS=("${@:5}")

export TASK="${TASK:-Isaac-Motion-Tracking-Mixed-Wall-Brush-NoWallCollision-DreamControl-KimodoFingertipVelocityMatchedAntiJitter-v0}"
export MIXED_WALL_BRUSH_PRIOR="${MIXED_WALL_BRUSH_PRIOR:-/project/huyue/src/TrajGen/sample/Wall_Brush_Mixed_102H_108V_20260708/wall_brush_mixed_102h_108v_prior_references_dreamcontrol_staged250_visual_source_v1.npz}"
export WALL_BRUSH_PRIOR="$MIXED_WALL_BRUSH_PRIOR"
RANDOM_PHASE_RESET_ENABLED="${RANDOM_PHASE_RESET_ENABLED:-true}"
RANDOM_PHASE_MIN_REMAINING_S="${RANDOM_PHASE_MIN_REMAINING_S:-2.0}"
RESET_JOINT_POSITION_NOISE_RANGE="${RESET_JOINT_POSITION_NOISE_RANGE:-0.015}"
RESET_JOINT_VELOCITY_NOISE_RANGE="${RESET_JOINT_VELOCITY_NOISE_RANGE:-0.05}"
RESET_ROOT_XY_NOISE_RANGE="${RESET_ROOT_XY_NOISE_RANGE:-0.015}"
RESET_ROOT_Z_NOISE_RANGE="${RESET_ROOT_Z_NOISE_RANGE:-0.005}"
RESET_ROOT_YAW_NOISE_RANGE="${RESET_ROOT_YAW_NOISE_RANGE:-0.02}"
RESET_ROOT_VELOCITY_NOISE_RANGE="${RESET_ROOT_VELOCITY_NOISE_RANGE:-0.05}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

bash "$SCRIPT_DIR/workstation_wall_brush_kimodo_antijitter_train.sh" \
  "$NUM_ENVS" \
  "$MAX_ITERATIONS" \
  "" \
  "" \
  "$RUN_NAME" \
  "$RESUME_ACTION_STD" \
  env.random_phase_reset_enabled="$RANDOM_PHASE_RESET_ENABLED" \
  env.random_phase_min_remaining_s="$RANDOM_PHASE_MIN_REMAINING_S" \
  env.reset_joint_position_noise_range="$RESET_JOINT_POSITION_NOISE_RANGE" \
  env.reset_joint_velocity_noise_range="$RESET_JOINT_VELOCITY_NOISE_RANGE" \
  env.reset_root_xy_noise_range="$RESET_ROOT_XY_NOISE_RANGE" \
  env.reset_root_z_noise_range="$RESET_ROOT_Z_NOISE_RANGE" \
  env.reset_root_yaw_noise_range="$RESET_ROOT_YAW_NOISE_RANGE" \
  env.reset_root_velocity_noise_range="$RESET_ROOT_VELOCITY_NOISE_RANGE" \
  "${EXTRA_ARGS[@]}"
