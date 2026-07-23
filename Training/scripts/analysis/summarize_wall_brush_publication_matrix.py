#!/usr/bin/env python3
"""Aggregate the seeded mixed wall-brush publication matrix."""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from pathlib import Path

from publication_evidence_integrity import payload_fingerprint, validate_stage_marker


METRICS = {
    "survival_rate": "survival_rate",
    "broad_success_rate": "dreamcontrol_style_success_rate",
    "milestone_rate": "training_milestone_pass_rate",
    "strict_success_rate": "acceptance_target_pass_rate",
    "tip_error_m": "mean_reference_error_m",
    "row_error_m": "mean_row_yz_error_m",
    "wall_error_m": "mean_wall_x_error_m",
    "coverage": "mean_row_coverage",
    "action_jitter": "mean_active_action_delta_l2",
    "max_action_delta_l2": "max_active_action_delta_l2",
    "tip_accel_mps2": "mean_brush_tip_accel_mps2",
    "tip_jerk_mps3": "mean_brush_tip_jerk_mps3",
    "max_tip_jerk_mps3": "max_brush_tip_jerk_mps3",
    "max_foot_slip_m": "max_foot_slip_m",
    "root_roll_pitch_ang_vel_rms_rps": "rms_root_roll_pitch_ang_vel_rps",
    "root_roll_pitch_ang_vel_p95_rps": "p95_root_roll_pitch_ang_vel_rps",
    "base_lateral_speed_rms_mps": "rms_base_lateral_speed_mps",
    "lower_body_joint_vel_rms_rps": "rms_lower_body_joint_vel_rps",
    "lower_body_action_delta_p95_l2": "p95_lower_body_action_delta_l2",
    "left_arm_action_delta_p95_l2": "p95_left_arm_action_delta_l2",
    "torso_angle_terminations": "total_torso_angle_terminations",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    return parser.parse_args()


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def load_run(specification: dict, root: Path, manifest: dict) -> dict:
    run_dir = root / specification["relative_dir"]
    path = run_dir / "eval210.json"
    report_path = path.parent / "distillation_report.json"
    if not path.is_file() or not report_path.is_file():
        raise ValueError(f"expected run artifacts are missing: {run_dir}")
    report = _load_json(report_path)
    payload = _load_json(path)
    summary = payload["summary"]
    expected_checkpoint = (run_dir / "model_0.pt").resolve()
    manifest_fingerprint = manifest["manifest_fingerprint"]
    validate_stage_marker(
        run_dir / "TRAIN_DONE.json",
        manifest_fingerprint,
        f"train:{run_dir}",
        [
            Path(report["horizontal_dataset"]),
            Path(report["vertical_dataset"]),
            Path(report["template_checkpoint"]),
        ],
        [run_dir / "model_0.pt", report_path],
    )
    validate_stage_marker(
        run_dir / "EVAL_DONE.json",
        manifest_fingerprint,
        f"eval:{run_dir}",
        [
            run_dir / "model_0.pt",
            Path(manifest["paths"]["mixed_prior"]),
            Path(manifest["paths"]["robot_usd"]),
        ],
        [path],
    )
    if Path(summary["checkpoint"]).resolve() != expected_checkpoint:
        raise ValueError(f"evaluation checkpoint identity mismatch: {path}")
    expected_prior_ids = list(range(int(manifest["evaluation"]["priors"])))
    prior_ids = sorted(int(row["prior_id"]) for row in payload["per_prior"])
    if prior_ids != expected_prior_ids:
        raise ValueError(f"evaluation prior count mismatch: {path}")
    if int(report["train_seed"]) != int(specification["seed"]):
        raise ValueError(f"training seed mismatch: {report_path}")
    if int(report["split_seed"]) != int(manifest["split_seed"]):
        raise ValueError(f"split seed mismatch: {report_path}")
    if report["observation_ablation"] != specification["observation_ablation"]:
        raise ValueError(f"observation ablation mismatch: {report_path}")
    if Path(report["output_checkpoint"]).resolve() != expected_checkpoint:
        raise ValueError(f"distillation output checkpoint mismatch: {report_path}")
    expected_protocol = {
        "task": "Isaac-Motion-Tracking-Mixed-Clean-Commanded-Wall-Brush-NoWallCollision-DreamControl-KimodoFingertipVelocityMatchedAntiJitter-v0",
        "num_steps": int(manifest["evaluation"]["steps"]),
        "action_smoothing_alpha": float(manifest["evaluation"]["action_smoothing_alpha"]),
        "observation_noise_scale": 0.0,
    }
    for key, expected in expected_protocol.items():
        if summary.get(key) != expected:
            raise ValueError(f"evaluation protocol mismatch for {key}: {path}")
    row = {
        "variant": specification["variant"],
        "observation_ablation": report["observation_ablation"],
        "seed": int(report["train_seed"]),
        "split_seed": int(report["split_seed"]),
        "dagger_round": int(specification["dagger_round"]),
        "training_samples": int(report["training_sample_count"]),
        "validation_samples": int(report["validation_sample_count"]),
        "validation_mse": float(report["validation_mse"]),
    }
    for output_name, source_name in METRICS.items():
        row[output_name] = float(summary[source_name])
    return row


def mean_and_stdev(values: list[float]) -> tuple[float, float]:
    return statistics.mean(values), statistics.stdev(values) if len(values) > 1 else 0.0


def exact_mcnemar_pvalue(first_only: int, second_only: int) -> float:
    discordant = first_only + second_only
    if discordant == 0:
        return 1.0
    tail = min(first_only, second_only)
    probability = sum(math.comb(discordant, value) for value in range(tail + 1)) / (2**discordant)
    return min(1.0, 2.0 * probability)


def paired_success_rows(first_path: Path, second_path: Path, label: str, seed: int) -> list[dict]:
    first_rows = _load_json(first_path)["per_prior"]
    second_rows = _load_json(second_path)["per_prior"]
    first = {int(row["prior_id"]): row for row in first_rows}
    second = {int(row["prior_id"]): row for row in second_rows}
    if len(first) != len(first_rows) or len(second) != len(second_rows) or set(first) != set(second):
        raise ValueError(f"paired comparison has invalid prior alignment: {first_path} vs {second_path}")
    fields = {
        "broad_success": lambda row: bool(row["n_successes"]),
        "strict_success": lambda row: bool(row["acceptance_target_pass"]),
    }
    rows = []
    for metric, predicate in fields.items():
        pairs = [(predicate(first[prior_id]), predicate(second[prior_id])) for prior_id in sorted(first)]
        first_only = sum(a and not b for a, b in pairs)
        second_only = sum(b and not a for a, b in pairs)
        first_rate = statistics.mean(a for a, _ in pairs)
        second_rate = statistics.mean(b for _, b in pairs)
        rows.append(
            {
                "comparison": label,
                "seed": seed,
                "metric": metric,
                "prior_count": len(pairs),
                "first_rate": first_rate,
                "second_rate": second_rate,
                "difference_second_minus_first": second_rate - first_rate,
                "first_only": first_only,
                "second_only": second_only,
                "mcnemar_exact_pvalue": exact_mcnemar_pvalue(first_only, second_only),
            }
        )
    return rows


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError("cannot write an empty publication matrix")
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    manifest_path = args.root / "manifest.json"
    if not manifest_path.is_file():
        raise ValueError(f"publication matrix manifest is missing: {manifest_path}")
    manifest = _load_json(manifest_path)
    recorded_fingerprint = manifest.pop("manifest_fingerprint")
    if payload_fingerprint(manifest) != recorded_fingerprint:
        raise ValueError("publication matrix manifest fingerprint is invalid")
    manifest["manifest_fingerprint"] = recorded_fingerprint
    expected_runs = manifest["expected_runs"]
    expected_paths = {
        (args.root / run["relative_dir"] / "eval210.json").resolve()
        for run in expected_runs
    }
    observed_paths = {path.resolve() for path in args.root.glob("*/*/round*/eval210.json")}
    if observed_paths != expected_paths:
        raise ValueError(
            f"publication matrix result set mismatch: "
            f"missing={sorted(str(path) for path in expected_paths - observed_paths)}, "
            f"extra={sorted(str(path) for path in observed_paths - expected_paths)}"
        )
    for seed in manifest["seeds"]:
        for round_index in (1, 2):
            dataset_dir = args.root / "full" / f"seed_{seed}" / f"round{round_index}_dataset"
            base_dir = (
                Path(manifest["paths"]["teacher_dataset_dir"])
                if round_index == 1
                else args.root / "full" / f"seed_{seed}" / "round1_dataset"
            )
            validate_stage_marker(
                dataset_dir / "COLLECT_DONE.json",
                manifest["manifest_fingerprint"],
                f"collect:{dataset_dir}",
                [
                    base_dir / "horizontal_teacher.pt",
                    base_dir / "vertical_teacher.pt",
                    args.root / "full" / f"seed_{seed}" / f"round{round_index - 1}" / "model_0.pt",
                    Path(manifest["paths"]["horizontal_checkpoint"]),
                    Path(manifest["paths"]["vertical_checkpoint"]),
                    Path(manifest["paths"]["mixed_prior"]),
                    Path(manifest["paths"]["robot_usd"]),
                ],
                [
                    dataset_dir / "horizontal_teacher.pt",
                    dataset_dir / "vertical_teacher.pt",
                    dataset_dir / "dagger_report.json",
                ],
            )
    run_rows = [load_run(specification, args.root, manifest) for specification in expected_runs]
    run_rows.sort(key=lambda row: (row["variant"], row["dagger_round"], row["seed"]))

    expected_seeds = sorted(int(seed) for seed in manifest["seeds"])
    for variant, specification in manifest["variants"].items():
        for dagger_round in specification["dagger_rounds"]:
            selected = [
                row
                for row in run_rows
                if row["variant"] == variant and row["dagger_round"] == dagger_round
            ]
            if sorted(row["seed"] for row in selected) != expected_seeds:
                raise ValueError(f"incomplete seed group: {variant} round {dagger_round}")

    for controlled_variant in ("controlled_no_direction", "controlled_no_future"):
        for seed in expected_seeds:
            controlled_report = _load_json(
                args.root
                / controlled_variant
                / f"seed_{seed}"
                / "round1"
                / "distillation_report.json"
            )
            shared_dir = (args.root / "full" / f"seed_{seed}" / "round1_dataset").resolve()
            for axis in ("horizontal", "vertical"):
                if Path(controlled_report[f"{axis}_dataset"]).parent.resolve() != shared_dir:
                    raise ValueError(
                        f"{controlled_variant} seed {seed} does not use the full-policy shared DAgger dataset"
                    )
    write_csv(args.root / "runs.csv", run_rows)

    grouped: dict[tuple[str, str, int], list[dict]] = {}
    for row in run_rows:
        key = (row["variant"], row["observation_ablation"], row["dagger_round"])
        grouped.setdefault(key, []).append(row)

    summary_rows = []
    summary_json = []
    numeric_metrics = ["validation_mse", *METRICS]
    for (variant, observation_ablation, dagger_round), rows in sorted(grouped.items()):
        item = {
            "variant": variant,
            "observation_ablation": observation_ablation,
            "dagger_round": dagger_round,
            "seed_count": len(rows),
            "seeds": " ".join(str(row["seed"]) for row in rows),
            "split_seed": rows[0]["split_seed"],
        }
        nested = {
            "variant": variant,
            "observation_ablation": observation_ablation,
            "dagger_round": dagger_round,
            "seeds": [row["seed"] for row in rows],
            "split_seed": rows[0]["split_seed"],
            "metrics": {},
        }
        for metric in numeric_metrics:
            mean, stdev = mean_and_stdev([float(row[metric]) for row in rows])
            item[f"{metric}_mean"] = mean
            item[f"{metric}_stdev"] = stdev
            nested["metrics"][metric] = {"mean": mean, "stdev": stdev}
        summary_rows.append(item)
        summary_json.append(nested)

    write_csv(args.root / "summary.csv", summary_rows)
    (args.root / "summary.json").write_text(
        json.dumps(summary_json, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    paired_rows = []
    for seed in sorted({row["seed"] for row in run_rows}):
        seed_dir = f"seed_{seed}"
        comparisons = (
            (
                "full_round0_vs_round1",
                args.root / "full" / seed_dir / "round0" / "eval210.json",
                args.root / "full" / seed_dir / "round1" / "eval210.json",
            ),
            (
                "full_round1_vs_round2",
                args.root / "full" / seed_dir / "round1" / "eval210.json",
                args.root / "full" / seed_dir / "round2" / "eval210.json",
            ),
            (
                "full_vs_controlled_no_direction_round1",
                args.root / "full" / seed_dir / "round1" / "eval210.json",
                args.root / "controlled_no_direction" / seed_dir / "round1" / "eval210.json",
            ),
            (
                "full_vs_controlled_no_future_round1",
                args.root / "full" / seed_dir / "round1" / "eval210.json",
                args.root / "controlled_no_future" / seed_dir / "round1" / "eval210.json",
            ),
        )
        for label, first_path, second_path in comparisons:
            if first_path.exists() and second_path.exists():
                paired_rows.extend(paired_success_rows(first_path, second_path, label, seed))
    if paired_rows:
        write_csv(args.root / "paired_comparisons.csv", paired_rows)

    print(
        f"[INFO] Wrote {len(run_rows)} runs, {len(summary_rows)} groups, "
        f"and {len(paired_rows)} paired tests under {args.root}"
    )


if __name__ == "__main__":
    main()
