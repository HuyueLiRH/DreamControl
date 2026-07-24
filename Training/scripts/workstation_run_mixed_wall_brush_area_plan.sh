#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 4 || $# -gt 7 ]]; then
    echo "usage: $0 Y_MIN Y_MAX Z_MIN Z_MAX [MODE] [RUN_NAME] [WALL_X]" >&2
    exit 2
fi

Y_MIN="$1"
Y_MAX="$2"
Z_MIN="$3"
Z_MAX="$4"
MODE="${5:-auto}"
RUN_NAME="${6:-mixed_area_plan_$(date +%Y%m%d_%H%M%S)}"
WALL_X="${7:-0.47}"

source /project/huyue/src/DreamControl/scripts/workstation_wall_brush_env.sh
cd "$DREAMCONTROL_ROOT/Training"

MIXED_SOURCE_PRIOR="${MIXED_SOURCE_PRIOR:-$TRAJGEN_ROOT/sample/Wall_Brush_Mixed_102H_108V_20260708/wall_brush_mixed_102h_108v_prior_references_dreamcontrol_staged250_visual_source_v1.npz}"
MIXED_CHECKPOINT="${MIXED_CHECKPOINT:-$DREAMCONTROL_ROOT/Training/logs/rsl_rl/g1/mixed_clean_commanded_two_teacher_dagger_epsfixed_round1_20260710/model_0.pt}"
TASK="Isaac-Motion-Tracking-Mixed-Clean-Commanded-Wall-Brush-NoWallCollision-DreamControl-KimodoFingertipVelocityMatchedAntiJitter-v0"
WALL_BRUSH_LOG_ROOT="${WALL_BRUSH_LOG_ROOT:-/project/huyue/logs/wall_brush}"
PLAN="$WALL_BRUSH_LOG_ROOT/plans/${RUN_NAME}.json"
PRIOR_DIR="$TRAJGEN_ROOT/sample/Wall_Brush_AreaPlan_${RUN_NAME}"
PRIOR="$PRIOR_DIR/${RUN_NAME}.npz"
EVAL="$WALL_BRUSH_LOG_ROOT/eval/${RUN_NAME}.json"
VIDEO_DIR="$WALL_BRUSH_LOG_ROOT/videos/${RUN_NAME}"

mkdir -p "$(dirname "$PLAN")" "$PRIOR_DIR" "$(dirname "$EVAL")"
python scripts/mixed_wall_brush_area_planner.py \
    --region-id "$RUN_NAME" \
    --wall-x "$WALL_X" \
    --y-min "$Y_MIN" \
    --y-max "$Y_MAX" \
    --z-min "$Z_MIN" \
    --z-max "$Z_MAX" \
    --mode "$MODE" \
    --output "$PLAN"

python - "$PLAN" <<'PY'
import json
import sys

plan = json.load(open(sys.argv[1], encoding="utf-8"))
if not plan["continuous_execution_ready"]:
    raise SystemExit(f"[BLOCKED] {plan['blocked_reason']}")
print(
    f"[READY] stations={plan['station_count']} strokes={plan['stroke_count']} "
    f"coverage={plan['coverage']['coverage_ratio']:.3%}"
)
PY

python scripts/build_mixed_wall_brush_area_plan_prior.py \
    "$MIXED_SOURCE_PRIOR" \
    "$PLAN" \
    "$PRIOR"

read -r PRIOR_IDS HORIZONTAL_COUNT < <(
    python - "$PLAN" <<'PY'
import json
import sys

plan = json.load(open(sys.argv[1], encoding="utf-8"))
strokes = plan["stations"][0]["strokes"]
print(",".join(map(str, range(len(strokes)))), sum(s["axis"] == "horizontal" for s in strokes))
PY
)

VIDEO_ARGS=()
if [[ "${VIDEO:-0}" == "1" ]]; then
    VIDEO_ARGS=(
        --video
        --video_folder "$VIDEO_DIR"
        --video_name "$RUN_NAME"
    )
fi

TERM=xterm python scripts/reinforcement_learning/rsl_rl/eval_wall_brush_policy_sequence.py \
    --task "$TASK" \
    --checkpoint "$MIXED_CHECKPOINT" \
    --prior_file "$PRIOR" \
    --prior_ids "$PRIOR_IDS" \
    --horizontal_count "$HORIZONTAL_COUNT" \
    --steps_per_stroke 499 \
    --output "$EVAL" \
    --headless \
    --device cuda:0 \
    "${VIDEO_ARGS[@]}"

echo "plan=$PLAN"
echo "prior=$PRIOR"
echo "eval=$EVAL"
