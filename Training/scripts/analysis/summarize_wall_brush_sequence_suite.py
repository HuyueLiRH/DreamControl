#!/usr/bin/env python3
"""Aggregate complete-chain wall-brush sequence evaluations."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import statistics
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", required=True, type=Path)
    parser.add_argument("--results_dir", required=True, type=Path)
    return parser.parse_args()


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    args = parse_args()
    suite = json.loads(args.suite.read_text(encoding="utf-8"))
    run_manifest_path = args.results_dir / "run_manifest.json"
    if not run_manifest_path.is_file():
        raise ValueError(f"sequence run manifest is missing: {run_manifest_path}")
    run_manifest = json.loads(run_manifest_path.read_text(encoding="utf-8"))
    if int(run_manifest["sequence_count"]) != len(suite["sequences"]):
        raise ValueError("sequence run manifest count does not match the suite")
    identities = (
        ("checkpoint", Path(run_manifest["checkpoint"]), run_manifest["checkpoint_sha256"]),
        ("suite", args.suite, run_manifest["suite_sha256"]),
        ("prior", Path(run_manifest["prior_file"]), run_manifest["prior_sha256"]),
    )
    for label, path, expected_sha in identities:
        if sha256_file(path) != expected_sha:
            raise ValueError(f"sequence {label} SHA256 does not match the run manifest")
    expected_names = {sequence["name"] for sequence in suite["sequences"]}
    result_names = {
        path.stem
        for path in args.results_dir.glob("*.json")
        if path.name not in {"run_manifest.json", "summary.json"}
    }
    if result_names != expected_names:
        raise ValueError(
            f"sequence result set mismatch: missing={sorted(expected_names - result_names)}, "
            f"extra={sorted(result_names - expected_names)}"
        )
    rows = []
    for sequence in suite["sequences"]:
        result_path = args.results_dir / f"{sequence['name']}.json"
        result = json.loads(result_path.read_text(encoding="utf-8"))
        if Path(result["checkpoint"]).resolve() != Path(run_manifest["checkpoint"]).resolve():
            raise ValueError(f"checkpoint identity mismatch: {result_path}")
        if Path(result["prior_file"]).resolve() != Path(suite["prior_file"]).resolve():
            raise ValueError(f"prior identity mismatch: {result_path}")
        if result["prior_ids"] != sequence["prior_ids"]:
            raise ValueError(f"prior ID mismatch: {result_path}")
        if len(result["segments"]) != len(sequence["prior_ids"]):
            raise ValueError(f"segment count mismatch: {result_path}")
        protocol_fields = (
            "task",
            "seed",
            "steps_per_stroke",
            "horizontal_count",
            "observation_corruption",
            "policy_mode",
        )
        for field in protocol_fields:
            if result.get(field) != run_manifest.get(field):
                raise ValueError(f"sequence protocol mismatch for {field}: {result_path}")
        jumps = [
            float(segment["first_action_jump_l2"])
            for segment in result["segments"][1:]
            if segment.get("first_action_jump_l2") is not None
        ]
        audit = result["continuous_execution_audit"]
        rows.append(
            {
                "name": sequence["name"],
                "category": sequence["category"],
                "pattern": sequence["pattern"],
                "stroke_count": len(sequence["prior_ids"]),
                "broad_chain_success": int(bool(result["direct_chain_success"])),
                "strict_chain_success": int(bool(result["strict_direct_chain_success"])),
                "broad_strokes": int(audit["segment_success_count"]),
                "strict_strokes": int(audit["strict_segment_success_count"]),
                "handoff_physical_reset_count": int(audit["handoff_physical_reset_count"]),
                "mean_action_jump_l2": statistics.mean(jumps) if jumps else 0.0,
                "max_action_jump_l2": max(jumps, default=0.0),
                "action_jump_under_0p8": int(all(value < 0.8 for value in jumps)),
            }
        )
    write_csv(args.results_dir / "runs.csv", rows)

    groups = []
    for category in sorted({row["category"] for row in rows}):
        selected = [row for row in rows if row["category"] == category]
        groups.append(
            {
                "category": category,
                "sequence_count": len(selected),
                "broad_chain_success_rate": statistics.mean(row["broad_chain_success"] for row in selected),
                "strict_chain_success_rate": statistics.mean(row["strict_chain_success"] for row in selected),
                "no_handoff_reset_rate": statistics.mean(
                    row["handoff_physical_reset_count"] == 0 for row in selected
                ),
                "smooth_handoff_chain_rate": statistics.mean(
                    row["action_jump_under_0p8"] for row in selected
                ),
                "mean_max_action_jump_l2": statistics.mean(row["max_action_jump_l2"] for row in selected),
            }
        )
    write_csv(args.results_dir / "summary.csv", groups)
    (args.results_dir / "summary.json").write_text(
        json.dumps(
            {
                "statistical_unit": "complete_sequence",
                "sequence_count": len(rows),
                "run_manifest": run_manifest,
                "groups": groups,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"[INFO] Summarized {len(rows)} complete sequences")


if __name__ == "__main__":
    main()
