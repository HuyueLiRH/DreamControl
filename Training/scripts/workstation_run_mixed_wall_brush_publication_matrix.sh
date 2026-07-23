#!/usr/bin/env bash
set -euo pipefail

source /project/huyue/src/DreamControl/scripts/workstation_wall_brush_env.sh
cd "$DREAMCONTROL_ROOT/Training"

OUTPUT_ROOT="${1:-/project/huyue/logs/wall_brush/publication_matrix_v2_20260723}"
SEEDS="${SEEDS:-7 42 123}"
SPLIT_SEED="${SPLIT_SEED:-42}"
COLLECTION_SEED="${COLLECTION_SEED:-7}"
EVAL_SEED="${EVAL_SEED:-7}"
EPOCHS="${EPOCHS:-100}"
PATIENCE="${PATIENCE:-15}"
DRY_RUN="${DRY_RUN:-0}"

TASK="Isaac-Motion-Tracking-Mixed-Clean-Commanded-Wall-Brush-NoWallCollision-DreamControl-KimodoFingertipVelocityMatchedAntiJitter-v0"
MIXED_PRIOR="${MIXED_PRIOR:-/project/huyue/src/TrajGen/sample/Wall_Brush_Mixed_102H_108V_20260708/wall_brush_mixed_102h_108v_prior_references_dreamcontrol_staged250_visual_source_v1.npz}"
TEACHER_DATASET_DIR="${TEACHER_DATASET_DIR:-/project/huyue/logs/wall_brush/distillation/teachers_clean_20260710}"
TEMPLATE_CHECKPOINT="${TEMPLATE_CHECKPOINT:-$DREAMCONTROL_ROOT/Training/logs/rsl_rl/g1/2026-06-26_13-13-53-Wall-Brush-NoWallCollision-DreamControl-KimodoFingertipVelocityMatchedAntiJitter-a_accepted102_velocitymatched_fromscratch_8192env_20000iter_20260626/model_19999.pt}"
HORIZONTAL_CHECKPOINT="${HORIZONTAL_CHECKPOINT:-$TEMPLATE_CHECKPOINT}"
VERTICAL_CHECKPOINT="${VERTICAL_CHECKPOINT:-$DREAMCONTROL_ROOT/Training/logs/rsl_rl/g1/2026-07-07_11-04-42-Vertical-Wall-Brush-NoWallCollision-DreamControl-KimodoFingertipVelocityMatchedAntiJitter-a_vertical_wall_brush_onecolumn108_model19999_continue10000_jittertrend_20260707/model_29998.pt}"
KIMODO_G1SKEL34_USD="${KIMODO_G1SKEL34_USD:-$DREAMCONTROL_ROOT/Training/HumanoidVerse/humanoidverse/data/robots/g1/g1_kimodo_g1skel34_robot_only_collision_attached_single_articulation.usd}"

export KIMODO_G1SKEL34_USD

for required in \
  "$MIXED_PRIOR" \
  "$TEACHER_DATASET_DIR/horizontal_teacher.pt" \
  "$TEACHER_DATASET_DIR/vertical_teacher.pt" \
  "$TEMPLATE_CHECKPOINT" \
  "$HORIZONTAL_CHECKPOINT" \
  "$VERTICAL_CHECKPOINT" \
  "$KIMODO_G1SKEL34_USD"; do
  if [[ ! -f "$required" ]]; then
    echo "[ERROR] Required publication-matrix input is missing: $required" >&2
    exit 2
  fi
done

mkdir -p "$OUTPUT_ROOT"
MANIFEST_FINGERPRINT="$(
python - "$OUTPUT_ROOT/manifest.json" "$SEEDS" "$SPLIT_SEED" "$COLLECTION_SEED" "$EVAL_SEED" "$EPOCHS" "$PATIENCE" "$MIXED_PRIOR" "$TEACHER_DATASET_DIR" "$TEMPLATE_CHECKPOINT" "$HORIZONTAL_CHECKPOINT" "$VERTICAL_CHECKPOINT" "$KIMODO_G1SKEL34_USD" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path("scripts/analysis").resolve()))
from publication_evidence_integrity import sha256_file, write_or_validate_manifest

(
    path,
    seeds,
    split_seed,
    collection_seed,
    eval_seed,
    epochs,
    patience,
    mixed_prior,
    teacher_dataset_dir,
    template_checkpoint,
    horizontal_checkpoint,
    vertical_checkpoint,
    robot_usd,
) = sys.argv[1:]
seed_values = [int(value) for value in seeds.split()]
source_paths = [
    Path("scripts/reinforcement_learning/rsl_rl/train_wall_brush_distilled_student.py"),
    Path("scripts/reinforcement_learning/rsl_rl/wall_brush_distillation_contract.py"),
    Path("scripts/reinforcement_learning/rsl_rl/collect_wall_brush_dagger.py"),
    Path("scripts/reinforcement_learning/rsl_rl/eval_wall_brush_policy_102prior.py"),
    Path("scripts/analysis/publication_evidence_integrity.py"),
    Path("scripts/analysis/summarize_wall_brush_publication_matrix.py"),
    Path("scripts/workstation_run_mixed_wall_brush_publication_matrix.sh"),
]
external_inputs = [
    Path(mixed_prior),
    Path(teacher_dataset_dir) / "horizontal_teacher.pt",
    Path(teacher_dataset_dir) / "vertical_teacher.pt",
    Path(template_checkpoint),
    Path(horizontal_checkpoint),
    Path(vertical_checkpoint),
    Path(robot_usd),
]
variants = {
    "full": {
        "observation_ablation": "none",
        "dagger_rounds": [0, 1, 2],
        "dataset_source": "own_on_policy_dagger",
    },
    "controlled_no_direction": {
        "observation_ablation": "no_direction_command",
        "dagger_rounds": [1],
        "dataset_source": "full_same_seed_round1_dataset",
    },
    "controlled_no_future": {
        "observation_ablation": "no_future_references",
        "dagger_rounds": [1],
        "dataset_source": "full_same_seed_round1_dataset",
    },
}
expected_runs = []
for variant, specification in variants.items():
    for seed in seed_values:
        for round_index in specification["dagger_rounds"]:
            expected_runs.append(
                {
                    "variant": variant,
                    "observation_ablation": specification["observation_ablation"],
                    "seed": seed,
                    "dagger_round": round_index,
                    "relative_dir": f"{variant}/seed_{seed}/round{round_index}",
                }
            )
payload = {
    "experiment": "mixed_wall_brush_model0_publication_matrix",
    "schema_version": 2,
    "seeds": seed_values,
    "split_seed": int(split_seed),
    "collection_seed": int(collection_seed),
    "evaluation_seed": int(eval_seed),
    "epochs": int(epochs),
    "patience": int(patience),
    "variants": variants,
    "expected_runs": expected_runs,
    "paths": {
        "mixed_prior": str(Path(mixed_prior).resolve()),
        "teacher_dataset_dir": str(Path(teacher_dataset_dir).resolve()),
        "template_checkpoint": str(Path(template_checkpoint).resolve()),
        "horizontal_checkpoint": str(Path(horizontal_checkpoint).resolve()),
        "vertical_checkpoint": str(Path(vertical_checkpoint).resolve()),
        "robot_usd": str(Path(robot_usd).resolve()),
    },
    "evaluation": {
        "priors": 210,
        "steps": 500,
        "deterministic": True,
        "observation_corruption": False,
        "action_smoothing_alpha": 1.0,
    },
    "source_sha256": {str(source): sha256_file(source) for source in source_paths},
    "external_inputs": {
        str(source.resolve()): sha256_file(source)
        for source in external_inputs
    },
}
manifest = write_or_validate_manifest(Path(path), payload)
print(manifest["manifest_fingerprint"])
PY
)"

run_stage() {
  local marker="$1"
  local log_file="$2"
  local stage="$3"
  shift 3
  local inputs=()
  local outputs=()
  local mode=""
  while [[ "$#" -gt 0 && "$1" != "--" ]]; do
    if [[ "$1" == "--input" || "$1" == "--output" ]]; then
      mode="$1"
      shift
      continue
    fi
    if [[ "$mode" == "--input" ]]; then
      inputs+=("$1")
    elif [[ "$mode" == "--output" ]]; then
      outputs+=("$1")
    else
      echo "[ERROR] run_stage paths require --input or --output" >&2
      exit 2
    fi
    shift
  done
  if [[ "$#" -eq 0 ]]; then
    echo "[ERROR] run_stage requires -- before the command" >&2
    exit 2
  fi
  shift
  if [[ -f "$marker" ]]; then
    local validate_args=(
      scripts/analysis/publication_evidence_integrity.py
      validate-stage
      --marker "$marker"
      --manifest-fingerprint "$MANIFEST_FINGERPRINT"
      --stage "$stage"
    )
    local input
    for input in "${inputs[@]}"; do
      validate_args+=(--input "$input")
    done
    local output
    for output in "${outputs[@]}"; do
      validate_args+=(--output "$output")
    done
    python "${validate_args[@]}"
    echo "[SKIP verified] $marker"
    return
  fi
  local output
  for output in "${outputs[@]}"; do
    if [[ -e "$output" ]]; then
      echo "[ERROR] Untracked stage output already exists: $output" >&2
      exit 2
    fi
  done
  mkdir -p "$(dirname "$marker")"
  if [[ "$DRY_RUN" == "1" ]]; then
    printf "[DRY-RUN]"
    printf " %q" "$@"
    printf "\n"
    return
  fi
  echo "[RUN] $marker"
  "$@" >"$log_file" 2>&1
  local mark_args=(
    scripts/analysis/publication_evidence_integrity.py
    mark-stage
    --marker "$marker"
    --manifest-fingerprint "$MANIFEST_FINGERPRINT"
    --stage "$stage"
  )
  local input
  for input in "${inputs[@]}"; do
    mark_args+=(--input "$input")
  done
  for output in "${outputs[@]}"; do
    mark_args+=(--output "$output")
  done
  python "${mark_args[@]}"
}

train_student() {
  local dataset_dir="$1"
  local output_dir="$2"
  local seed="$3"
  local ablation="$4"
  run_stage "$output_dir/TRAIN_DONE.json" "$output_dir/train.log" "train:$output_dir" \
    --input "$dataset_dir/horizontal_teacher.pt" \
    --input "$dataset_dir/vertical_teacher.pt" \
    --input "$TEMPLATE_CHECKPOINT" \
    --output "$output_dir/model_0.pt" \
    --output "$output_dir/distillation_report.json" \
    -- \
    python scripts/reinforcement_learning/rsl_rl/train_wall_brush_distilled_student.py \
      --horizontal_dataset "$dataset_dir/horizontal_teacher.pt" \
      --vertical_dataset "$dataset_dir/vertical_teacher.pt" \
      --template_checkpoint "$TEMPLATE_CHECKPOINT" \
      --output_checkpoint "$output_dir/model_0.pt" \
      --report "$output_dir/distillation_report.json" \
      --device cuda:0 \
      --epochs "$EPOCHS" \
      --patience "$PATIENCE" \
      --seed "$seed" \
      --split_seed "$SPLIT_SEED" \
      --observation_ablation "$ablation"
}

collect_dagger() {
  local base_dataset_dir="$1"
  local student_checkpoint="$2"
  local output_dir="$3"
  local round_index="$4"
  run_stage "$output_dir/COLLECT_DONE.json" "$output_dir/collect.log" "collect:$output_dir" \
    --input "$base_dataset_dir/horizontal_teacher.pt" \
    --input "$base_dataset_dir/vertical_teacher.pt" \
    --input "$student_checkpoint" \
    --input "$HORIZONTAL_CHECKPOINT" \
    --input "$VERTICAL_CHECKPOINT" \
    --input "$MIXED_PRIOR" \
    --input "$KIMODO_G1SKEL34_USD" \
    --output "$output_dir/horizontal_teacher.pt" \
    --output "$output_dir/vertical_teacher.pt" \
    --output "$output_dir/dagger_report.json" \
    -- \
    python scripts/reinforcement_learning/rsl_rl/collect_wall_brush_dagger.py \
      --task "$TASK" \
      --headless \
      --device cuda:0 \
      --seed "$COLLECTION_SEED" \
      --num_envs 210 \
      --num_steps 500 \
      --student_checkpoint "$student_checkpoint" \
      --horizontal_teacher_checkpoint "$HORIZONTAL_CHECKPOINT" \
      --vertical_teacher_checkpoint "$VERTICAL_CHECKPOINT" \
      --base_horizontal_dataset "$base_dataset_dir/horizontal_teacher.pt" \
      --base_vertical_dataset "$base_dataset_dir/vertical_teacher.pt" \
      --output_dir "$output_dir" \
      --teacher_blend 0.25 \
      --stride 2 \
      --round_index "$round_index" \
      env.episode_length_s=10.0 \
      env.ref_motions_path="$MIXED_PRIOR" \
      env.observations.policy.enable_corruption=false
}

evaluate_student() {
  local checkpoint="$1"
  local output_dir="$2"
  run_stage "$output_dir/EVAL_DONE.json" "$output_dir/eval.log" "eval:$output_dir" \
    --input "$checkpoint" \
    --input "$MIXED_PRIOR" \
    --input "$KIMODO_G1SKEL34_USD" \
    --output "$output_dir/eval210.json" \
    -- \
    python scripts/reinforcement_learning/rsl_rl/eval_wall_brush_policy_102prior.py \
      --task "$TASK" \
      --headless \
      --device cuda:0 \
      --seed "$EVAL_SEED" \
      --num_envs 210 \
      --num_steps 500 \
      --observation_noise_scale 0.0 \
      --action_smoothing_alpha 1.0 \
      --brush_link right_wrist_yaw_link \
      --brush_tip_mode kimodo_local_fingertip \
      --checkpoint "$checkpoint" \
      --output "$output_dir/eval210.json" \
      env.episode_length_s=10.0 \
      env.ref_motions_path="$MIXED_PRIOR" \
      env.observations.policy.enable_corruption=false
}

run_variant_seed() {
  local variant="$1"
  local ablation="$2"
  local max_round="$3"
  local seed="$4"
  local seed_dir="$OUTPUT_ROOT/$variant/seed_$seed"

  train_student "$TEACHER_DATASET_DIR" "$seed_dir/round0" "$seed" "$ablation"
  evaluate_student "$seed_dir/round0/model_0.pt" "$seed_dir/round0"

  collect_dagger "$TEACHER_DATASET_DIR" "$seed_dir/round0/model_0.pt" "$seed_dir/round1_dataset" 1
  train_student "$seed_dir/round1_dataset" "$seed_dir/round1" "$seed" "$ablation"
  evaluate_student "$seed_dir/round1/model_0.pt" "$seed_dir/round1"

  if [[ "$max_round" -ge 2 ]]; then
    collect_dagger "$seed_dir/round1_dataset" "$seed_dir/round1/model_0.pt" "$seed_dir/round2_dataset" 2
    train_student "$seed_dir/round2_dataset" "$seed_dir/round2" "$seed" "$ablation"
    evaluate_student "$seed_dir/round2/model_0.pt" "$seed_dir/round2"
  fi
}

for seed in $SEEDS; do
  run_variant_seed full none 2 "$seed"
done

for seed in $SEEDS; do
  shared_dataset="$OUTPUT_ROOT/full/seed_$seed/round1_dataset"
  controlled_dir="$OUTPUT_ROOT/controlled_no_direction/seed_$seed/round1"
  train_student "$shared_dataset" "$controlled_dir" "$seed" no_direction_command
  evaluate_student "$controlled_dir/model_0.pt" "$controlled_dir"

  controlled_dir="$OUTPUT_ROOT/controlled_no_future/seed_$seed/round1"
  train_student "$shared_dataset" "$controlled_dir" "$seed" no_future_references
  evaluate_student "$controlled_dir/model_0.pt" "$controlled_dir"
done

if [[ "$DRY_RUN" != "1" ]]; then
  python scripts/analysis/summarize_wall_brush_publication_matrix.py \
    --root "$OUTPUT_ROOT"
fi

echo "[INFO] Publication matrix root: $OUTPUT_ROOT"
