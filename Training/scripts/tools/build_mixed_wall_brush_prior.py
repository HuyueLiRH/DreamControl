#!/usr/bin/env python3
"""Build a mixed horizontal+vertical wall-brush DreamControl prior bundle."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


STRICT_NON_MOTION_KEYS = {
    "fps",
    "motion_fps",
    "dt",
    "motion_dt",
    "episode_length_s",
}


def _motion_count(bundle: dict[str, np.ndarray]) -> int:
    if "dreamcontrol_dof_pos" not in bundle:
        raise KeyError("missing required key: dreamcontrol_dof_pos")
    value = bundle["dreamcontrol_dof_pos"]
    if value.ndim < 2:
        raise ValueError(f"dreamcontrol_dof_pos must be motion-major, got shape {value.shape}")
    return int(value.shape[0])


def _can_concat(value: np.ndarray, count: int) -> bool:
    return value.ndim > 0 and int(value.shape[0]) == count


def _same_scalar_or_array(left: np.ndarray, right: np.ndarray, key: str) -> np.ndarray:
    if left.shape != right.shape or not np.array_equal(left, right):
        raise ValueError(f"non-motion key {key!r} differs between horizontal and vertical bundles")
    return left


def build_mixed_prior(horizontal_path: Path, vertical_path: Path, output_path: Path) -> dict[str, int]:
    horizontal_npz = np.load(horizontal_path, allow_pickle=True)
    vertical_npz = np.load(vertical_path, allow_pickle=True)
    horizontal = {key: horizontal_npz[key] for key in horizontal_npz.files}
    vertical = {key: vertical_npz[key] for key in vertical_npz.files}
    horizontal_count = _motion_count(horizontal)
    vertical_count = _motion_count(vertical)

    mixed: dict[str, np.ndarray] = {}
    all_keys = sorted(set(horizontal) | set(vertical))
    for key in all_keys:
        if key not in horizontal or key not in vertical:
            raise KeyError(f"key {key!r} is not present in both bundles")
        h_value = horizontal[key]
        v_value = vertical[key]
        if _can_concat(h_value, horizontal_count) and _can_concat(v_value, vertical_count):
            if h_value.shape[1:] != v_value.shape[1:]:
                raise ValueError(f"motion key {key!r} has incompatible shapes {h_value.shape} and {v_value.shape}")
            mixed[key] = np.concatenate([h_value, v_value], axis=0)
        else:
            try:
                mixed[key] = _same_scalar_or_array(h_value, v_value, key)
            except ValueError:
                if key in STRICT_NON_MOTION_KEYS:
                    raise
                mixed[f"horizontal_{key}"] = h_value
                mixed[f"vertical_{key}"] = v_value

    mixed_count = horizontal_count + vertical_count
    mixed["wall_brush_stroke_axis"] = np.concatenate(
        [
            np.zeros(horizontal_count, dtype=np.int64),
            np.ones(vertical_count, dtype=np.int64),
        ],
        axis=0,
    )
    mixed["horizontal_motion_count"] = np.array(horizontal_count, dtype=np.int64)
    mixed["vertical_motion_count"] = np.array(vertical_count, dtype=np.int64)
    mixed["mixed_motion_count"] = np.array(mixed_count, dtype=np.int64)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(output_path, **mixed)
    return {
        "horizontal_motion_count": horizontal_count,
        "vertical_motion_count": vertical_count,
        "mixed_motion_count": mixed_count,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--horizontal", required=True, type=Path)
    parser.add_argument("--vertical", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--report", type=Path, default=None)
    args = parser.parse_args()

    summary = build_mixed_prior(args.horizontal, args.vertical, args.output)
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
