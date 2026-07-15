#!/usr/bin/env bash
set -euo pipefail

STAGE="${1:-}"
case "$STAGE" in
  1)
    SEQUENCE_MIN_STROKES=1
    SEQUENCE_MAX_STROKES=1
    DEFAULT_RANDOM_PHASE_RATIO=0.20
    DEFAULT_HANDOFF_RATIO=0.00
    ;;
  2)
    SEQUENCE_MIN_STROKES=2
    SEQUENCE_MAX_STROKES=2
    DEFAULT_RANDOM_PHASE_RATIO=0.25
    DEFAULT_HANDOFF_RATIO=0.20
    ;;
  3)
    SEQUENCE_MIN_STROKES=3
    SEQUENCE_MAX_STROKES=3
    DEFAULT_RANDOM_PHASE_RATIO=0.30
    DEFAULT_HANDOFF_RATIO=0.35
    ;;
  4)
    SEQUENCE_MIN_STROKES=5
    SEQUENCE_MAX_STROKES=6
    DEFAULT_RANDOM_PHASE_RATIO=0.35
    DEFAULT_HANDOFF_RATIO=0.50
    ;;
  *)
    echo "stage must be one of 1, 2, 3, or 4" >&2
    exit 2
    ;;
esac

NUM_ENVS="${2:-4096}"
MAX_ITERATIONS="${3:-500}"
RUN_NAME="${4:-mixed_sequence_robust_v1_stage${STAGE}}"
LOAD_RUN="${5:-mixed_clean_commanded_two_teacher_dagger_epsfixed_round1_20260710}"
CHECKPOINT="${6:-model_0.pt}"
EXTRA_ARGS=("${@:7}")

SEQUENCE_RANDOM_PHASE_RESET_RATIO="${SEQUENCE_RANDOM_PHASE_RESET_RATIO:-$DEFAULT_RANDOM_PHASE_RATIO}"
HANDOFF_BUFFER_RESET_RATIO="${HANDOFF_BUFFER_RESET_RATIO:-$DEFAULT_HANDOFF_RATIO}"
OBSERVATION_CORRUPTION="${OBSERVATION_CORRUPTION:-true}"
case "$OBSERVATION_CORRUPTION" in
  true|false) ;;
  *)
    echo "OBSERVATION_CORRUPTION must be true or false" >&2
    exit 2
    ;;
esac

export ACCEPT_EULA=Y
export OMNI_KIT_ACCEPT_EULA=YES
export ISAACLAB_ROOT="${ISAACLAB_ROOT:-/project/huyue/src/IsaacLab}"
export DREAMCONTROL_ROOT="${DREAMCONTROL_ROOT:-/project/huyue/src/DreamControl}"
export DREAMCONTROL_PYTHON="${DREAMCONTROL_PYTHON:-/project/huyue/envs/dreamcontrol_train/bin/python}"
export PYTHONPATH="$DREAMCONTROL_ROOT/Training/isaac_utils:$DREAMCONTROL_ROOT/Training/source/isaaclab_assets:$ISAACLAB_ROOT/isaac_utils:$ISAACLAB_ROOT/source/isaaclab:$ISAACLAB_ROOT/source/isaaclab_tasks:$ISAACLAB_ROOT/source/isaaclab_assets:$ISAACLAB_ROOT/source/isaaclab_rl:$ISAACLAB_ROOT/source/isaaclab_mimic:${PYTHONPATH:-}"
export KIMODO_G1SKEL34_USD="${KIMODO_G1SKEL34_USD:-$DREAMCONTROL_ROOT/Training/HumanoidVerse/humanoidverse/data/robots/g1/g1_kimodo_g1skel34_robot_only_collision_attached_single_articulation.usd}"

MIXED_PRIOR="${MIXED_PRIOR:-/project/huyue/src/TrajGen/sample/Wall_Brush_Mixed_102H_108V_20260708/wall_brush_mixed_102h_108v_prior_references_dreamcontrol_staged250_visual_source_v1.npz}"
export WALL_BRUSH_STABILITY_ANCHOR="${WALL_BRUSH_STABILITY_ANCHOR:-$DREAMCONTROL_ROOT/Training/logs/rsl_rl/g1/$LOAD_RUN/$CHECKPOINT}"

cd "$DREAMCONTROL_ROOT/Training"

COMMAND=(
  env TERM=xterm
  "$DREAMCONTROL_PYTHON"
  scripts/reinforcement_learning/rsl_rl/train.py
  --task Isaac-Motion-Tracking-Mixed-Clean-Commanded-Wall-Brush-NoWallCollision-DreamControl-KimodoFingertip-SequenceRobust-v1
  --headless
  --device cuda:0
  --num_envs "$NUM_ENVS"
  --max_iterations "$MAX_ITERATIONS"
  --run_name "$RUN_NAME"
  --resume
  --load_run "$LOAD_RUN"
  --checkpoint "$CHECKPOINT"
  --reset_optimizer_on_resume
  --resume_action_std 0.003
  --no_init_at_random_ep_len
  --freeze_obs_normalization
  "${EXTRA_ARGS[@]}"
  "env.ref_motions_path=$MIXED_PRIOR"
  "env.wall_brush_stability_anchor_checkpoint=$WALL_BRUSH_STABILITY_ANCHOR"
  "env.sequence_min_strokes=$SEQUENCE_MIN_STROKES"
  "env.sequence_max_strokes=$SEQUENCE_MAX_STROKES"
  "env.sequence_random_phase_reset_ratio=$SEQUENCE_RANDOM_PHASE_RESET_RATIO"
  "env.handoff_buffer_reset_ratio=$HANDOFF_BUFFER_RESET_RATIO"
  "env.observations.policy.enable_corruption=$OBSERVATION_CORRUPTION"
)

if [[ "${DRY_RUN:-0}" == "1" ]]; then
  printf '%q ' "${COMMAND[@]}"
  printf '\n'
  exit 0
fi

"${COMMAND[@]}"
