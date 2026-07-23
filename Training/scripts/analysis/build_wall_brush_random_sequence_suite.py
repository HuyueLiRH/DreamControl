#!/usr/bin/env python3
"""Build a reproducible suite of complete no-reset wall-brush sequences."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


PATTERNS = ("HHH", "VVV", "HVH", "VHV", "HVHVHV", "random6")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prior_file", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=20260723)
    parser.add_argument("--per_pattern", type=int, default=5)
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def random_pattern(rng: np.random.Generator) -> str:
    while True:
        value = "".join(rng.choice(("H", "V"), size=6).tolist())
        if "H" in value and "V" in value and value not in {"HHHVVV", "VVVHHH"}:
            return value


def select_sequence(
    pattern: str,
    params: np.ndarray,
    horizontal_ids: np.ndarray,
    vertical_ids: np.ndarray,
    rng: np.random.Generator,
) -> list[int]:
    center = np.asarray((rng.uniform(0.89, 0.99), rng.uniform(-0.035, 0.035)))
    used = set()
    result = []
    for axis in pattern:
        candidates = horizontal_ids if axis == "H" else vertical_ids
        jittered_center = center + rng.normal(0.0, (0.015, 0.010))
        distances = np.square((params[candidates, 0] - jittered_center[0]) / 0.10)
        distances += np.square((params[candidates, 1] - jittered_center[1]) / 0.08)
        distances += rng.uniform(0.0, 0.05, size=len(candidates))
        ordered = candidates[np.argsort(distances)]
        selected = next(int(value) for value in ordered if int(value) not in used)
        used.add(selected)
        result.append(selected)
        center = 0.75 * center + 0.25 * params[selected, :2]
    return result


def main() -> None:
    args = parse_args()
    if args.per_pattern <= 0:
        raise ValueError("per_pattern must be positive")
    rng = np.random.default_rng(args.seed)

    with np.load(args.prior_file, allow_pickle=False) as source:
        params = np.asarray(source["patch_params"], dtype=np.float64)
        horizontal_count = int(np.asarray(source["horizontal_motion_count"]).reshape(()))

    ids = np.arange(len(params), dtype=np.int64)
    reliable = (
        np.isclose(params[:, 3], 0.45, atol=1.0e-6)
        & (params[:, 0] >= 0.88)
        & (params[:, 0] <= 1.00)
        & (np.abs(params[:, 1]) <= 0.045)
    )
    horizontal_ids = ids[reliable & (ids < horizontal_count)]
    vertical_ids = ids[reliable & (ids >= horizontal_count)]
    if len(horizontal_ids) < 6 or len(vertical_ids) < 6:
        raise ValueError("insufficient reliable-envelope candidates for the sequence suite")

    sequences = []
    for pattern_name in PATTERNS:
        for index in range(args.per_pattern):
            pattern = random_pattern(rng) if pattern_name == "random6" else pattern_name
            prior_ids = select_sequence(pattern, params, horizontal_ids, vertical_ids, rng)
            sequences.append(
                {
                    "name": f"{pattern_name.lower()}_{index:02d}",
                    "category": pattern_name,
                    "pattern": pattern,
                    "prior_ids": prior_ids,
                    "target_params": [[float(value) for value in params[prior_id]] for prior_id in prior_ids],
                }
            )

    payload = {
        "protocol": "mixed_wall_brush_random_no_reset_sequence_suite",
        "statistical_unit": "complete_sequence",
        "seed": args.seed,
        "per_pattern": args.per_pattern,
        "sequence_count": len(sequences),
        "horizontal_count": horizontal_count,
        "prior_file": str(args.prior_file.resolve()),
        "prior_sha256": sha256_file(args.prior_file),
        "reliable_envelope": {
            "wall_x_m": 0.45,
            "height_m": [0.88, 1.00],
            "lateral_center_m": [-0.045, 0.045],
        },
        "sequences": sequences,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"[INFO] Wrote {len(sequences)} complete sequences to {args.output}")


if __name__ == "__main__":
    main()
