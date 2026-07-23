#!/usr/bin/env python3
"""Build a reproducible in-range target-parameter interpolation probe."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np

from build_mixed_wall_brush_heldout_probe import (
    MOTION_FIELDS,
    PARAMETER_COLUMNS,
    _blend,
    _blend_quaternions,
    _corner_weights,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--count_per_axis", type=int, default=20)
    parser.add_argument("--seed", type=int, default=20260723)
    parser.add_argument(
        "--max_corner_weight",
        type=float,
        default=0.92,
        help="Reject probes too close to one training-grid corner.",
    )
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sample_targets(
    params: np.ndarray,
    count: int,
    rng: np.random.Generator,
    max_corner_weight: float,
) -> list[tuple[tuple[float, float, float], list[tuple[int, float]]]]:
    if count <= 0:
        raise ValueError("count_per_axis must be positive")
    columns = params[:, PARAMETER_COLUMNS]
    low = np.min(columns, axis=0)
    high = np.max(columns, axis=0)
    margin = np.maximum((high - low) * 0.01, 1.0e-4)
    results = []
    attempts = 0
    while len(results) < count and attempts < 100_000:
        attempts += 1
        target_array = rng.uniform(low + margin, high - margin)
        target = tuple(float(value) for value in target_array)
        if np.any(np.all(np.isclose(columns, target_array, atol=1.0e-6), axis=1)):
            continue
        if any(np.linalg.norm(target_array - np.asarray(existing[0])) < 1.0e-3 for existing in results):
            continue
        try:
            weights = _corner_weights(params, target)
        except ValueError:
            continue
        if max(weight for _, weight in weights) > max_corner_weight:
            continue
        results.append((target, weights))
    if len(results) != count:
        raise RuntimeError(f"generated only {len(results)} of {count} requested interpolation targets")
    return results


def main() -> None:
    args = parse_args()
    if not 0.0 < args.max_corner_weight < 1.0:
        raise ValueError("max_corner_weight must be in (0, 1)")
    rng = np.random.default_rng(args.seed)

    with np.load(args.input, allow_pickle=False) as source:
        horizontal_count = int(np.asarray(source["horizontal_motion_count"]).reshape(()))
        params = np.asarray(source["patch_params"], dtype=np.float64)
        root_rot = np.asarray(source["dreamcontrol_root_rot"], dtype=np.float32)
        constraint_frames = np.asarray(source["constraint_frames"], dtype=np.int64)

        probes = []
        probe_axes = []
        probe_names = []
        probe_targets = []
        probe_sources = []
        specifications = (
            ("horizontal", params[:horizontal_count], 0),
            ("vertical", params[horizontal_count:], horizontal_count),
        )
        for axis_name, family_params, family_offset in specifications:
            targets = sample_targets(
                family_params,
                args.count_per_axis,
                rng,
                args.max_corner_weight,
            )
            for probe_index, (target, local_weights) in enumerate(targets):
                weighted_ids = [(motion_id + family_offset, weight) for motion_id, weight in local_weights]
                probe = {field: _blend(np.asarray(source[field]), weighted_ids) for field in MOTION_FIELDS}
                probe["dreamcontrol_root_rot"] = _blend_quaternions(root_rot, weighted_ids)
                probe["constraint_frames"] = constraint_frames[weighted_ids[0][0]].copy()
                probes.append(probe)
                probe_axes.append(0 if axis_name == "horizontal" else 1)
                probe_targets.append(target)
                probe_names.append(f"heldout_interp_{axis_name}_{probe_index:02d}")
                probe_sources.append(
                    ",".join(f"{motion_id}:{weight:.8f}" for motion_id, weight in weighted_ids if weight > 1.0e-10)
                )

        output = {field: np.stack([probe[field] for probe in probes], axis=0) for field in MOTION_FIELDS}
        output["dreamcontrol_root_rot"] = np.stack(
            [probe["dreamcontrol_root_rot"] for probe in probes], axis=0
        )
        output["constraint_frames"] = np.stack([probe["constraint_frames"] for probe in probes], axis=0)
        output["fps"] = np.asarray(source["fps"])
        output["names"] = np.asarray(probe_names)
        output["wall_brush_stroke_axis"] = np.asarray(probe_axes, dtype=np.int64)
        output["horizontal_motion_count"] = np.asarray(args.count_per_axis, dtype=np.int64)
        output["vertical_motion_count"] = np.asarray(args.count_per_axis, dtype=np.int64)
        output["mixed_motion_count"] = np.asarray(len(probes), dtype=np.int64)
        output["heldout_target_params"] = np.asarray(probe_targets, dtype=np.float32)
        output["heldout_source_weights"] = np.asarray(probe_sources)
        output["heldout_protocol"] = np.asarray("target_parameter_interpolation")
        output["heldout_seed"] = np.asarray(args.seed, dtype=np.int64)
        output["heldout_max_corner_weight"] = np.asarray(args.max_corner_weight, dtype=np.float32)
        output["heldout_source_path"] = np.asarray(str(args.input.resolve()))
        output["heldout_source_sha256"] = np.asarray(sha256_file(args.input))

        for field in (
            "dreamcontrol_brush_offset",
            "control_fps",
            "control_steps_per_episode",
            "episode_length_s",
            "stage_frame_names",
            "stage_frame_ranges",
            "dreamcontrol_training_reference_contract",
            "dreamcontrol_pose_source",
            "dreamcontrol_root_source",
            "dreamcontrol_dof_pos_source",
        ):
            if field in source.files:
                output[field] = np.asarray(source[field])

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **output)
    print(f"output={args.output}")
    print(
        f"motion_count={len(probes)} horizontal={args.count_per_axis} "
        f"vertical={args.count_per_axis} protocol=target_parameter_interpolation"
    )


if __name__ == "__main__":
    main()
