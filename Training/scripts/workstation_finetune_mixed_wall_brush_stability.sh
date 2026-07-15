#!/usr/bin/env bash
set -euo pipefail

NUM_ENVS="${1:-4096}"
MAX_ITERATIONS="${2:-500}"
RUN_NAME="${3:-mixed_clean_commanded_stability_finetune_smoke}"
LOAD_RUN="${4:-mixed_clean_commanded_two_teacher_dagger_epsfixed_round1_20260710}"
CHECKPOINT="${5:-model_0.pt}"
EXTRA_ARGS=("${@:6}")

export ACCEPT_EULA=Y
export OMNI_KIT_ACCEPT_EULA=YES
export ISAACLAB_ROOT="${ISAACLAB_ROOT:-/project/huyue/src/IsaacLab}"
export DREAMCONTROL_ROOT="${DREAMCONTROL_ROOT:-/project/huyue/src/DreamControl}"
export DREAMCONTROL_PYTHON="${DREAMCONTROL_PYTHON:-/project/huyue/envs/dreamcontrol_train/bin/python}"
export PYTHONPATH="$DREAMCONTROL_ROOT/Training/isaac_utils:$DREAMCONTROL_ROOT/Training/source/isaaclab_assets:$ISAACLAB_ROOT/isaac_utils:$ISAACLAB_ROOT/source/isaaclab:$ISAACLAB_ROOT/source/isaaclab_tasks:$ISAACLAB_ROOT/source/isaaclab_assets:$ISAACLAB_ROOT/source/isaaclab_rl:$ISAACLAB_ROOT/source/isaaclab_mimic:${PYTHONPATH:-}"
cd "$DREAMCONTROL_ROOT/Training"

export KIMODO_G1SKEL34_USD="${KIMODO_G1SKEL34_USD:-$DREAMCONTROL_ROOT/Training/HumanoidVerse/humanoidverse/data/robots/g1/g1_kimodo_g1skel34_robot_only_collision_attached_single_articulation.usd}"
export WALL_BRUSH_STABILITY_ANCHOR="$DREAMCONTROL_ROOT/Training/logs/rsl_rl/g1/$LOAD_RUN/$CHECKPOINT"
MIXED_PRIOR="${MIXED_PRIOR:-/project/huyue/src/TrajGen/sample/Wall_Brush_Mixed_102H_108V_20260708/wall_brush_mixed_102h_108v_prior_references_dreamcontrol_staged250_visual_source_v1.npz}"

TERM=xterm "$DREAMCONTROL_PYTHON" scripts/reinforcement_learning/rsl_rl/train.py \
  --task Isaac-Motion-Tracking-Mixed-Clean-Commanded-Wall-Brush-NoWallCollision-DreamControl-KimodoFingertipVelocityMatched-StabilityFineTune-v0 \
  --headless \
  --device cuda:0 \
  --num_envs "$NUM_ENVS" \
  --max_iterations "$MAX_ITERATIONS" \
  --run_name "$RUN_NAME" \
  --resume \
  --load_run "$LOAD_RUN" \
  --checkpoint "$CHECKPOINT" \
  --reset_optimizer_on_resume \
  --resume_action_std 0.003 \
  --no_init_at_random_ep_len \
  --freeze_obs_normalization \
  "${EXTRA_ARGS[@]}" \
  env.episode_length_s=10.0 \
  env.ref_motions_path="$MIXED_PRIOR" \
  env.wall_brush_stability_anchor_checkpoint="$WALL_BRUSH_STABILITY_ANCHOR"
