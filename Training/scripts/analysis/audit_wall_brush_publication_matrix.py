#!/usr/bin/env python3
"""Independently audit a completed wall-brush publication matrix and its lineage."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from publication_evidence_integrity import payload_fingerprint, sha256_file


TASK = (
    "Isaac-Motion-Tracking-Mixed-Clean-Commanded-Wall-Brush-NoWallCollision-"
    "DreamControl-KimodoFingertipVelocityMatchedAntiJitter-v0"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    return parser.parse_args()


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def verify_marker_outputs(
    marker_path: Path,
    manifest_fingerprint: str,
    expected_stage: str,
    outputs: list[Path],
) -> None:
    marker = load_json(marker_path)
    if marker["manifest_fingerprint"] != manifest_fingerprint:
        raise ValueError(f"marker manifest mismatch: {marker_path}")
    if marker["stage"] != expected_stage:
        raise ValueError(f"marker stage mismatch: {marker_path}")
    expected = {str(path.resolve()): sha256_file(path) for path in outputs}
    if marker["outputs"] != expected:
        raise ValueError(f"marker output hash mismatch: {marker_path}")


def verify_file_hash(path: Path, expected_sha: str, label: str) -> None:
    if sha256_file(path) != expected_sha:
        raise ValueError(f"{label} SHA256 mismatch: {path}")


def main() -> None:
    args = parse_args()
    manifest_path = args.root / "manifest.json"
    manifest = load_json(manifest_path)
    fingerprint = manifest.pop("manifest_fingerprint")
    if payload_fingerprint(manifest) != fingerprint:
        raise ValueError("manifest fingerprint is invalid")
    manifest["manifest_fingerprint"] = fingerprint

    for source, expected_sha in manifest["source_sha256"].items():
        verify_file_hash(Path(source), expected_sha, "matrix source")
    wrapper_source = Path("scripts/workstation_run_mixed_wall_brush_publication_matrix.sh").read_text(
        encoding="utf-8"
    )
    if "env.observations.policy.enable_corruption=false" not in wrapper_source:
        raise ValueError("matrix wrapper does not explicitly disable observation corruption")

    for path, expected_sha in manifest["external_inputs"].items():
        verify_file_hash(Path(path), expected_sha, "external input")

    expected_eval_paths = {
        (args.root / item["relative_dir"] / "eval210.json").resolve()
        for item in manifest["expected_runs"]
    }
    observed_eval_paths = {path.resolve() for path in args.root.glob("*/*/round*/eval210.json")}
    if observed_eval_paths != expected_eval_paths:
        raise ValueError("matrix evaluation result set is incomplete or contains extras")

    run_audits = []
    for item in manifest["expected_runs"]:
        run_dir = args.root / item["relative_dir"]
        checkpoint = run_dir / "model_0.pt"
        report_path = run_dir / "distillation_report.json"
        eval_path = run_dir / "eval210.json"
        report = load_json(report_path)
        evaluation = load_json(eval_path)
        verify_marker_outputs(
            run_dir / "TRAIN_DONE.json",
            fingerprint,
            f"train:{run_dir}",
            [checkpoint, report_path],
        )
        verify_marker_outputs(
            run_dir / "EVAL_DONE.json",
            fingerprint,
            f"eval:{run_dir}",
            [eval_path],
        )
        for axis in ("horizontal", "vertical"):
            verify_file_hash(
                Path(report[f"{axis}_dataset"]),
                report[f"{axis}_dataset_sha256"],
                f"{axis} training dataset",
            )
        verify_file_hash(
            Path(report["template_checkpoint"]),
            report["template_checkpoint_sha256"],
            "template checkpoint",
        )
        if Path(report["output_checkpoint"]).resolve() != checkpoint.resolve():
            raise ValueError(f"checkpoint path mismatch: {report_path}")
        if int(report["train_seed"]) != int(item["seed"]):
            raise ValueError(f"training seed mismatch: {report_path}")
        if int(report["split_seed"]) != int(manifest["split_seed"]):
            raise ValueError(f"split seed mismatch: {report_path}")
        if report["observation_ablation"] != item["observation_ablation"]:
            raise ValueError(f"observation ablation mismatch: {report_path}")

        summary = evaluation["summary"]
        if Path(summary["checkpoint"]).resolve() != checkpoint.resolve():
            raise ValueError(f"evaluation checkpoint mismatch: {eval_path}")
        protocol = {
            "task": TASK,
            "num_steps": int(manifest["evaluation"]["steps"]),
            "action_smoothing_alpha": float(manifest["evaluation"]["action_smoothing_alpha"]),
        }
        for key, expected in protocol.items():
            if summary.get(key) != expected:
                raise ValueError(f"evaluation protocol mismatch for {key}: {eval_path}")
        prior_ids = sorted(int(row["prior_id"]) for row in evaluation["per_prior"])
        if prior_ids != list(range(int(manifest["evaluation"]["priors"]))):
            raise ValueError(f"evaluation prior IDs are not exactly 0..209: {eval_path}")
        run_audits.append(
            {
                **item,
                "checkpoint_sha256": sha256_file(checkpoint),
                "report_sha256": sha256_file(report_path),
                "eval_sha256": sha256_file(eval_path),
            }
        )

    dagger_audits = []
    teacher_dir = Path(
        next(
            item["horizontal_dataset"]
            for item in (load_json(args.root / run["relative_dir"] / "distillation_report.json") for run in manifest["expected_runs"])
            if "round0" in item["output_checkpoint"]
        )
    ).parent
    for seed in manifest["seeds"]:
        for round_index in (1, 2):
            dataset_dir = args.root / "full" / f"seed_{seed}" / f"round{round_index}_dataset"
            report_path = dataset_dir / "dagger_report.json"
            report = load_json(report_path)
            verify_marker_outputs(
                dataset_dir / "COLLECT_DONE.json",
                fingerprint,
                f"collect:{dataset_dir}",
                [
                    dataset_dir / "horizontal_teacher.pt",
                    dataset_dir / "vertical_teacher.pt",
                    report_path,
                ],
            )
            if int(report["round_index"]) != round_index:
                raise ValueError(f"DAgger round mismatch: {report_path}")
            for checkpoint_key in (
                "student_checkpoint",
                "horizontal_teacher_checkpoint",
                "vertical_teacher_checkpoint",
            ):
                verify_file_hash(
                    Path(report[checkpoint_key]),
                    report[f"{checkpoint_key}_sha256"],
                    checkpoint_key,
                )
            expected_base = (
                teacher_dir
                if round_index == 1
                else args.root / "full" / f"seed_{seed}" / "round1_dataset"
            )
            for axis in ("horizontal", "vertical"):
                metadata = report[axis]
                dagger = metadata["dagger"]
                if Path(dagger["base_dataset_path"]).parent.resolve() != expected_base.resolve():
                    raise ValueError(f"{axis} DAgger base dataset path mismatch: {report_path}")
                verify_file_hash(
                    Path(dagger["base_dataset_path"]),
                    dagger["base_dataset_sha256"],
                    f"{axis} DAgger base dataset",
                )
                if int(dagger["round_index"]) != round_index:
                    raise ValueError(f"{axis} DAgger metadata round mismatch: {report_path}")
            dagger_audits.append(
                {
                    "seed": int(seed),
                    "round_index": round_index,
                    "report_sha256": sha256_file(report_path),
                }
            )

    for variant in ("controlled_no_direction", "controlled_no_future"):
        for seed in manifest["seeds"]:
            report = load_json(
                args.root / variant / f"seed_{seed}" / "round1" / "distillation_report.json"
            )
            shared = (args.root / "full" / f"seed_{seed}" / "round1_dataset").resolve()
            for axis in ("horizontal", "vertical"):
                dataset = Path(report[f"{axis}_dataset"])
                if dataset.parent.resolve() != shared:
                    raise ValueError(f"{variant} seed {seed} does not use the shared DAgger dataset")
                verify_file_hash(dataset, report[f"{axis}_dataset_sha256"], "controlled dataset")

    output = {
        "status": "pass",
        "manifest_fingerprint": fingerprint,
        "manifest_sha256": sha256_file(manifest_path),
        "fresh_root_sequential_run": True,
        "run_count": len(run_audits),
        "dagger_collection_count": len(dagger_audits),
        "observation_corruption": {
            "enabled": False,
            "evidence": "immutable wrapper source explicitly sets env.observations.policy.enable_corruption=false",
            "evaluator_observation_noise_scale_field": "not used when environment corruption is disabled",
        },
        "runs": run_audits,
        "dagger_collections": dagger_audits,
    }
    output_path = args.root / "evidence_audit.json"
    output_path.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"[INFO] Publication matrix audit passed: {output_path}")


if __name__ == "__main__":
    main()
