#!/usr/bin/env bash
set -euo pipefail

TASK="${TASK:-Isaac-Motion-Tracking-Wall-Brush-NoWallCollision-DreamControl-FalconResidual8D-v0}"
NUM_ENVS="${1:-1024}"
MAX_ITERATIONS="${2:-5}"
RUN_NAME="${3:-workstation_falcon_residual8d_short_smoke}"
EXTRA_ARGS=("${@:4}")

source /project/huyue/src/DreamControl/scripts/workstation_wall_brush_env.sh
cd "$DREAMCONTROL_ROOT/Training"

# Extra args are forwarded to train.py after run_name. Examples:
#   --resume --load_run <run> --load_checkpoint <model.pt>
#   --reset_optimizer_on_resume --resume_action_std 0.03
#   --seed 7 --no_init_at_random_ep_len
TERM=xterm python scripts/reinforcement_learning/rsl_rl/train.py \
  --task="$TASK" \
  --headless \
  --device cuda:0 \
  --num_envs "$NUM_ENVS" \
  --max_iterations "$MAX_ITERATIONS" \
  --run_name "$RUN_NAME" \
  "${EXTRA_ARGS[@]}" \
  env.episode_length_s=10.0 \
  env.ref_motions_path="$WALL_BRUSH_PRIOR"
