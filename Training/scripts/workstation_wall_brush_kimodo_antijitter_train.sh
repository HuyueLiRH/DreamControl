#!/usr/bin/env bash
set -euo pipefail

TASK="${TASK:-Isaac-Motion-Tracking-Wall-Brush-NoWallCollision-DreamControl-KimodoAntiJitter-v0}"
NUM_ENVS="${1:-8192}"
MAX_ITERATIONS="${2:-300}"
LOAD_RUN="${3:-}"
CHECKPOINT="${4:-}"
RUN_NAME="${5:-workstation_kimodo_antijitter_finetune}"
RESUME_ACTION_STD="${6:-0.0015}"
EXTRA_ARGS=("${@:7}")

source /project/huyue/src/DreamControl/scripts/workstation_wall_brush_env.sh
cd "$DREAMCONTROL_ROOT/Training"

KIMODO_G1SKEL34_SOURCE_USD="${KIMODO_G1SKEL34_SOURCE_USD:-$DREAMCONTROL_ROOT/Training/HumanoidVerse/humanoidverse/data/robots/g1/g1_kimodo_g1skel34_robot_only_collision_attached.usd}"
KIMODO_G1SKEL34_CLEAN_USD="${KIMODO_G1SKEL34_CLEAN_USD:-$DREAMCONTROL_ROOT/Training/HumanoidVerse/humanoidverse/data/robots/g1/g1_kimodo_g1skel34_robot_only_collision_attached_single_articulation.usd}"
KIMODO_G1SKEL34_CLEAN_USD_REPORT="${KIMODO_G1SKEL34_CLEAN_USD_REPORT:-/project/huyue/logs/wall_brush/diagnostics/kimodo_g1skel34_clean_usd_prepare.json}"

mkdir -p "$(dirname "$KIMODO_G1SKEL34_CLEAN_USD_REPORT")"
if [[ ! -f "$KIMODO_G1SKEL34_CLEAN_USD" || "$KIMODO_G1SKEL34_SOURCE_USD" -nt "$KIMODO_G1SKEL34_CLEAN_USD" ]]; then
  TERM=xterm python scripts/reinforcement_learning/rsl_rl/prepare_kimodo_g1skel34_clean_usd.py \
    --headless \
    --device cuda:0 \
    --input "$KIMODO_G1SKEL34_SOURCE_USD" \
    --output "$KIMODO_G1SKEL34_CLEAN_USD" \
    --report "$KIMODO_G1SKEL34_CLEAN_USD_REPORT" \
    --force \
    --strict
fi
export KIMODO_G1SKEL34_USD="$KIMODO_G1SKEL34_CLEAN_USD"

RESUME_ARGS=()
if [[ -n "$LOAD_RUN" && -n "$CHECKPOINT" ]]; then
  RESUME_ARGS+=(--resume --load_run "$LOAD_RUN" --checkpoint "$CHECKPOINT" --reset_optimizer_on_resume)
fi

TERM=xterm python scripts/reinforcement_learning/rsl_rl/train.py \
  --task="$TASK" \
  --headless \
  --device cuda:0 \
  --num_envs "$NUM_ENVS" \
  --max_iterations "$MAX_ITERATIONS" \
  --resume_action_std "$RESUME_ACTION_STD" \
  "${RESUME_ARGS[@]}" \
  "${EXTRA_ARGS[@]}" \
  --run_name "$RUN_NAME" \
  env.episode_length_s=10.0 \
  env.ref_motions_path="$WALL_BRUSH_PRIOR"
