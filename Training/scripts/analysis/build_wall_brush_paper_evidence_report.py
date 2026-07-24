#!/usr/bin/env python3
"""Build paper-ready tables from the validated mixed wall-brush evidence suite."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import statistics
from pathlib import Path


T_95_DF2 = 4.3026527297


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix_root", required=True, type=Path)
    parser.add_argument("--heldout_eval", required=True, type=Path)
    parser.add_argument("--sequence_summary", required=True, type=Path)
    parser.add_argument("--output_dir", required=True, type=Path)
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def format_mean_sd(metric: dict, scale: float = 1.0, digits: int = 2) -> str:
    return f"{metric['mean'] * scale:.{digits}f} +/- {metric['stdev'] * scale:.{digits}f}"


def ci95(metric: dict, n: int = 3, scale: float = 1.0) -> list[float]:
    mean = float(metric["mean"])
    stdev = float(metric["stdev"])
    half_width = T_95_DF2 * stdev / math.sqrt(n)
    return [(mean - half_width) * scale, (mean + half_width) * scale]


def markdown_table(headers: list[str], rows: list[list[str]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join("---" for _ in headers) + "|",
    ]
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    return "\n".join(lines)


def matrix_row(label: str, group: dict) -> list[str]:
    metrics = group["metrics"]
    return [
        label,
        format_mean_sd(metrics["broad_success_rate"], 100.0, 1),
        format_mean_sd(metrics["strict_success_rate"], 100.0, 1),
        format_mean_sd(metrics["survival_rate"], 100.0, 1),
        format_mean_sd(metrics["tip_error_m"], 1000.0, 1),
        format_mean_sd(metrics["tip_jerk_mps3"], 1.0, 2),
        format_mean_sd(metrics["max_foot_slip_m"], 1000.0, 1),
        format_mean_sd(metrics["root_roll_pitch_ang_vel_p95_rps"], 1.0, 2),
    ]


def heldout_group(rows: list[dict]) -> dict:
    return {
        "motion_count": len(rows),
        "broad_success_rate": statistics.mean(bool(row["n_successes"]) for row in rows),
        "strict_success_rate": statistics.mean(bool(row["acceptance_target_pass"]) for row in rows),
        "survival_rate": statistics.mean(bool(row["survived"]) for row in rows),
        "tip_error_m": statistics.mean(float(row["mean_reference_error_m"]) for row in rows),
        "tip_jerk_mps3": statistics.mean(float(row["mean_brush_tip_jerk_mps3"]) for row in rows),
        "max_foot_slip_m": statistics.mean(float(row["max_foot_slip_m"]) for row in rows),
        "root_roll_pitch_ang_vel_p95_rps": statistics.mean(
            float(row["p95_root_roll_pitch_ang_vel_rps"]) for row in rows
        ),
    }


def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    return ordered[int(fraction * (len(ordered) - 1))]


def main() -> None:
    args = parse_args()
    matrix_summary_path = args.matrix_root / "summary.json"
    paired_path = args.matrix_root / "paired_comparisons.csv"
    audit_path = args.matrix_root / "evidence_audit.json"
    required = [matrix_summary_path, paired_path, audit_path, args.heldout_eval, args.sequence_summary]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise ValueError(f"paper evidence inputs are missing: {missing}")

    matrix = load_json(matrix_summary_path)
    matrix_manifest = load_json(args.matrix_root / "manifest.json")
    matrix_audit = load_json(audit_path)
    if matrix_audit.get("status") != "pass":
        raise ValueError("publication matrix lineage audit did not pass")
    if matrix_audit["manifest_fingerprint"] != matrix_manifest["manifest_fingerprint"]:
        raise ValueError("publication matrix audit targets a different manifest")
    groups = {
        (item["variant"], int(item["dagger_round"])): item
        for item in matrix
    }
    expected_groups = {
        ("full", 0),
        ("full", 1),
        ("full", 2),
        ("controlled_no_direction", 1),
        ("controlled_no_future", 1),
    }
    if set(groups) != expected_groups:
        raise ValueError(f"unexpected publication matrix groups: {sorted(groups)}")
    expected_seeds = [7, 42, 123]
    if sorted(int(seed) for seed in matrix_manifest["seeds"]) != expected_seeds:
        raise ValueError("matrix manifest seeds are not exactly 7, 42, and 123")
    for item in groups.values():
        if sorted(int(seed) for seed in item["seeds"]) != expected_seeds:
            raise ValueError("paper matrix group seeds are not exactly 7, 42, and 123")

    headers = [
        "Method",
        "Broad success (%)",
        "Strict success (%)",
        "Survival (%)",
        "Tip error (mm)",
        "Tip jerk (m/s^3)",
        "Foot slip (mm)",
        "Torso p95 ang. vel. (rad/s)",
    ]
    method_rows = [
        matrix_row("BC", groups[("full", 0)]),
        matrix_row("BC + DAgger-1", groups[("full", 1)]),
        matrix_row("BC + DAgger-2", groups[("full", 2)]),
    ]
    ablation_rows = [
        matrix_row("Full, DAgger-1", groups[("full", 1)]),
        matrix_row("No direction command", groups[("controlled_no_direction", 1)]),
        matrix_row("No future references", groups[("controlled_no_future", 1)]),
    ]

    heldout = load_json(args.heldout_eval)
    heldout_manifest = load_json(args.heldout_eval.parent / "run_manifest.json")
    heldout_rows = heldout["per_prior"]
    if len(heldout_rows) != 40:
        raise ValueError("held-out interpolation protocol requires exactly 40 motions")
    heldout_groups = {
        "Horizontal": heldout_group(heldout_rows[:20]),
        "Vertical": heldout_group(heldout_rows[20:]),
        "Overall": heldout_group(heldout_rows),
    }
    heldout_table_rows = []
    for label, item in heldout_groups.items():
        heldout_table_rows.append(
            [
                label,
                str(item["motion_count"]),
                f"{100.0 * item['broad_success_rate']:.1f}",
                f"{100.0 * item['strict_success_rate']:.1f}",
                f"{100.0 * item['survival_rate']:.1f}",
                f"{1000.0 * item['tip_error_m']:.1f}",
                f"{item['tip_jerk_mps3']:.2f}",
                f"{1000.0 * item['max_foot_slip_m']:.1f}",
            ]
        )

    sequence = load_json(args.sequence_summary)
    if sequence["statistical_unit"] != "complete_sequence":
        raise ValueError("continuous evaluation must use complete sequences as the statistical unit")
    expected_checkpoint = (args.matrix_root / "full" / "seed_42" / "round1" / "model_0.pt").resolve()
    if Path(heldout_manifest["checkpoint"]).resolve() != expected_checkpoint:
        raise ValueError("heldout evaluation does not use the registered model_0 reproduction")
    if Path(sequence["run_manifest"]["checkpoint"]).resolve() != expected_checkpoint:
        raise ValueError("sequence evaluation does not use the registered model_0 reproduction")
    if heldout_manifest["checkpoint_sha256"] != sequence["run_manifest"]["checkpoint_sha256"]:
        raise ValueError("heldout and sequence evaluations use different checkpoint contents")
    sequence_rows = [
        [
            group["category"],
            str(group["sequence_count"]),
            f"{100.0 * group['broad_chain_success_rate']:.1f}",
            f"{100.0 * group['strict_chain_success_rate']:.1f}",
            f"{100.0 * group['no_handoff_reset_rate']:.1f}",
            f"{100.0 * group['smooth_handoff_chain_rate']:.1f}",
            f"{group['mean_max_action_jump_l2']:.3f}",
        ]
        for group in sequence["groups"]
    ]
    sequence_results = []
    for path in args.sequence_summary.parent.glob("*.json"):
        if path.name in {"summary.json", "run_manifest.json"}:
            continue
        sequence_results.append(load_json(path))
    if len(sequence_results) != int(sequence["sequence_count"]):
        raise ValueError("raw sequence result count does not match the sequence summary")
    segment_position_rows = []
    for index in range(max(len(result["segments"]) for result in sequence_results)):
        segments = [result["segments"][index] for result in sequence_results if len(result["segments"]) > index]
        jumps = [
            float(segment["first_action_jump_l2"])
            for segment in segments
            if segment.get("first_action_jump_l2") is not None
        ]
        segment_position_rows.append(
            {
                "stroke_index": index + 1,
                "sample_count": len(segments),
                "broad_success_rate": statistics.mean(
                    bool(segment["segment_success"]) for segment in segments
                ),
                "strict_success_rate": statistics.mean(
                    bool(segment["strict_segment_success"]) for segment in segments
                ),
                "mean_action_jump_l2": statistics.mean(jumps) if jumps else 0.0,
            }
        )
    same_direction_jumps = []
    switched_direction_jumps = []
    for result in sequence_results:
        for index, segment in enumerate(result["segments"][1:], start=1):
            previous_horizontal = int(result["prior_ids"][index - 1]) < 102
            current_horizontal = int(result["prior_ids"][index]) < 102
            target = same_direction_jumps if previous_horizontal == current_horizontal else switched_direction_jumps
            target.append(float(segment["first_action_jump_l2"]))
    handoff_groups = {
        "same_direction": {
            "count": len(same_direction_jumps),
            "mean_action_jump_l2": statistics.mean(same_direction_jumps),
            "p95_action_jump_l2": percentile(same_direction_jumps, 0.95),
            "max_action_jump_l2": max(same_direction_jumps),
        },
        "direction_switch": {
            "count": len(switched_direction_jumps),
            "mean_action_jump_l2": statistics.mean(switched_direction_jumps),
            "p95_action_jump_l2": percentile(switched_direction_jumps, 0.95),
            "max_action_jump_l2": max(switched_direction_jumps),
        },
    }
    overall_sequence = {
        "count": len(sequence_results),
        "broad_chain_success_rate": statistics.mean(
            bool(result["direct_chain_success"]) for result in sequence_results
        ),
        "strict_chain_success_rate": statistics.mean(
            bool(result["strict_direct_chain_success"]) for result in sequence_results
        ),
    }

    paired_rows = list(csv.DictReader(paired_path.open(encoding="utf-8")))
    paired_summary = {}
    for comparison in sorted({row["comparison"] for row in paired_rows}):
        selected = [row for row in paired_rows if row["comparison"] == comparison]
        paired_summary[comparison] = {
            metric: [
                {
                    "seed": int(row["seed"]),
                    "difference_second_minus_first": float(row["difference_second_minus_first"]),
                    "mcnemar_exact_pvalue": float(row["mcnemar_exact_pvalue"]),
                }
                for row in selected
                if row["metric"] == metric
            ]
            for metric in ("broad_success", "strict_success")
        }

    ci_summary = {
        f"{variant}_round{round_index}": {
            metric: ci95(group["metrics"][metric], 3)
            for metric in ("broad_success_rate", "strict_success_rate", "tip_jerk_mps3")
        }
        for (variant, round_index), group in groups.items()
    }
    evidence = {
        "matrix": matrix,
        "matrix_ci95": ci_summary,
        "paired_mcnemar": paired_summary,
        "heldout_interpolation": heldout_groups,
        "continuous_sequences": sequence,
        "continuous_sequence_overall": overall_sequence,
        "segment_position_analysis": segment_position_rows,
        "handoff_direction_analysis": handoff_groups,
        "provenance": {
            str(path.resolve()): sha256_file(path)
            for path in required
        },
        "interpretation_limits": [
            "The 40-motion held-out suite is target-parameter interpolation, not independently generated OOD motion.",
            "Training-seed statistics use three optimization/minibatch seeds with a fixed trajectory split and template.",
            "Continuous execution is reported per complete no-reset sequence.",
            "Deterministic evaluation disables observation corruption and action smoothing.",
        ],
    }

    sections = [
        "# Mixed Wall-Brush Paper Evidence",
        "",
        "## BC and DAgger",
        "",
        markdown_table(headers, method_rows),
        "",
        "Values are mean +/- standard deviation across optimization seeds 7, 42, and 123.",
        "",
        "## Controlled Observation Ablations",
        "",
        markdown_table(headers, ablation_rows),
        "",
        "The ablations use the same full-policy DAgger-1 state/action dataset for each matching seed.",
        "",
        "## In-Range Interpolation",
        "",
        f"Checkpoint: `{heldout['summary']['checkpoint']}`",
        "",
        markdown_table(
            [
                "Axis",
                "Motions",
                "Broad success (%)",
                "Strict success (%)",
                "Survival (%)",
                "Tip error (mm)",
                "Tip jerk (m/s^3)",
                "Foot slip (mm)",
            ],
            heldout_table_rows,
        ),
        "",
        "These motions are interpolated target-parameter probes inside the training envelope.",
        "",
        "## Continuous No-Reset Sequences",
        "",
        f"Checkpoint: `{sequence['run_manifest']['checkpoint']}`",
        "",
        markdown_table(
            [
                "Pattern",
                "Sequences",
                "Broad chain (%)",
                "Strict chain (%)",
                "No reset (%)",
                "Smooth handoff (%)",
                "Mean max action jump",
            ],
            sequence_rows,
        ),
        "",
        "The statistical unit is one complete sequence, not one stroke.",
        "",
        "## Continuous Failure Analysis",
        "",
        (
            f"Overall broad chain success: {100.0 * overall_sequence['broad_chain_success_rate']:.1f}% "
            f"({sum(bool(result['direct_chain_success']) for result in sequence_results)}/"
            f"{len(sequence_results)}); strict chain success: "
            f"{100.0 * overall_sequence['strict_chain_success_rate']:.1f}% "
            f"({sum(bool(result['strict_direct_chain_success']) for result in sequence_results)}/"
            f"{len(sequence_results)})."
        ),
        "",
        markdown_table(
            ["Stroke index", "Samples", "Broad success (%)", "Strict success (%)", "Mean action jump"],
            [
                [
                    str(row["stroke_index"]),
                    str(row["sample_count"]),
                    f"{100.0 * row['broad_success_rate']:.1f}",
                    f"{100.0 * row['strict_success_rate']:.1f}",
                    f"{row['mean_action_jump_l2']:.3f}",
                ]
                for row in segment_position_rows
            ],
        ),
        "",
        markdown_table(
            ["Handoff", "Count", "Mean action jump", "p95", "Max"],
            [
                [
                    label.replace("_", " "),
                    str(group["count"]),
                    f"{group['mean_action_jump_l2']:.3f}",
                    f"{group['p95_action_jump_l2']:.3f}",
                    f"{group['max_action_jump_l2']:.3f}",
                ]
                for label, group in handoff_groups.items()
            ],
        ),
    ]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "paper_evidence_tables.md").write_text(
        "\n".join(sections) + "\n",
        encoding="utf-8",
    )
    (args.output_dir / "paper_evidence.json").write_text(
        json.dumps(evidence, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(f"[INFO] Wrote paper evidence to {args.output_dir}")


if __name__ == "__main__":
    main()
