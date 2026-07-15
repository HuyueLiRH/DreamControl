#!/usr/bin/env python3
"""Build unseen in-range horizontal and vertical wall-brush interpolation probes."""

from __future__ import annotations

import argparse
import itertools
from pathlib import Path

import numpy as np


HORIZONTAL_TARGETS = (
    (0.86, -0.03, 0.43),
    (0.90, 0.00, 0.47),
    (0.98, 0.06, 0.43),
    (1.02, -0.06, 0.47),
)
VERTICAL_TARGETS = (
    (0.86, -0.06, 0.43),
    (0.89, -0.0225, 0.47),
    (0.98, 0.03, 0.47),
    (1.02, 0.06, 0.43),
)
PARAMETER_COLUMNS = (0, 1, 3)
MOTION_FIELDS = (
    "dreamcontrol_root_pos",
    "dreamcontrol_dof_pos",
    "dreamcontrol_true_wall_points",
    "dreamcontrol_brush_tip_ref",
)


def _bracket(values: np.ndarray, target: float) -> tuple[float, float, float]:
    values = np.unique(values.astype(np.float64))
    lower = values[values < target]
    upper = values[values > target]
    if lower.size == 0 or upper.size == 0:
        raise ValueError(f"target {target} is not strictly inside parameter range {values.tolist()}")
    low = float(lower[-1])
    high = float(upper[0])
    blend = (target - low) / (high - low)
    return low, high, blend


def _corner_weights(params: np.ndarray, target: tuple[float, float, float]) -> list[tuple[int, float]]:
    brackets = [_bracket(params[:, column], value) for column, value in zip(PARAMETER_COLUMNS, target)]
    result = []
    for selections in itertools.product((0, 1), repeat=3):
        corner = tuple(brackets[index][selection] for index, selection in enumerate(selections))
        matches = np.ones(len(params), dtype=bool)
        for column, value in zip(PARAMETER_COLUMNS, corner):
            matches &= np.isclose(params[:, column], value, atol=1.0e-6)
        ids = np.flatnonzero(matches)
        if len(ids) != 1:
            raise ValueError(f"expected one source motion for corner {corner}, got {ids.tolist()}")
        weight = 1.0
        for index, selection in enumerate(selections):
            blend = brackets[index][2]
            weight *= blend if selection else 1.0 - blend
        result.append((int(ids[0]), float(weight)))
    return result


def _blend(values: np.ndarray, weighted_ids: list[tuple[int, float]]) -> np.ndarray:
    result = np.zeros_like(values[weighted_ids[0][0]], dtype=np.float64)
    for motion_id, weight in weighted_ids:
        result += weight * values[motion_id]
    return result.astype(np.float32)


def _blend_quaternions(values: np.ndarray, weighted_ids: list[tuple[int, float]]) -> np.ndarray:
    reference = values[weighted_ids[0][0]].astype(np.float64)
    result = np.zeros_like(reference)
    for motion_id, weight in weighted_ids:
        candidate = values[motion_id].astype(np.float64)
        candidate = np.where(np.sum(reference * candidate, axis=-1, keepdims=True) < 0.0, -candidate, candidate)
        result += weight * candidate
    result /= np.maximum(np.linalg.norm(result, axis=-1, keepdims=True), 1.0e-8)
    return result.astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    with np.load(args.input, allow_pickle=False) as source:
        horizontal_count = int(np.asarray(source["horizontal_motion_count"]).reshape(()))
        params = np.asarray(source["patch_params"], dtype=np.float64)
        root_rot = np.asarray(source["dreamcontrol_root_rot"], dtype=np.float32)
        constraint_frames = np.asarray(source["constraint_frames"], dtype=np.int64)

        probes = []
        probe_axes = []
        probe_names = []
        probe_sources = []
        specifications = (
            ("horizontal", HORIZONTAL_TARGETS, params[:horizontal_count], 0),
            ("vertical", VERTICAL_TARGETS, params[horizontal_count:], horizontal_count),
        )
        for axis_name, targets, family_params, family_offset in specifications:
            for probe_index, target in enumerate(targets):
                if np.any(np.all(np.isclose(family_params[:, PARAMETER_COLUMNS], target, atol=1.0e-6), axis=1)):
                    raise ValueError(f"held-out target already exists in source data: {axis_name} {target}")
                local_weights = _corner_weights(family_params, target)
                weighted_ids = [(motion_id + family_offset, weight) for motion_id, weight in local_weights]
                probe = {field: _blend(np.asarray(source[field]), weighted_ids) for field in MOTION_FIELDS}
                probe["dreamcontrol_root_rot"] = _blend_quaternions(root_rot, weighted_ids)
                probe["constraint_frames"] = constraint_frames[weighted_ids[0][0]].copy()
                probes.append(probe)
                probe_axes.append(0 if axis_name == "horizontal" else 1)
                probe_names.append(
                    f"heldout_{axis_name}_{probe_index}_p0_{target[0]:.4f}_p1_{target[1]:.4f}_wall_{target[2]:.4f}"
                )
                probe_sources.append(
                    ",".join(f"{motion_id}:{weight:.6f}" for motion_id, weight in weighted_ids if weight > 1.0e-8)
                )

        output = {field: np.stack([probe[field] for probe in probes], axis=0) for field in MOTION_FIELDS}
        output["dreamcontrol_root_rot"] = np.stack(
            [probe["dreamcontrol_root_rot"] for probe in probes], axis=0
        )
        output["constraint_frames"] = np.stack([probe["constraint_frames"] for probe in probes], axis=0)
        output["fps"] = np.asarray(source["fps"])
        output["names"] = np.asarray(probe_names)
        output["wall_brush_stroke_axis"] = np.asarray(probe_axes, dtype=np.int64)
        output["horizontal_motion_count"] = np.asarray(len(HORIZONTAL_TARGETS), dtype=np.int64)
        output["vertical_motion_count"] = np.asarray(len(VERTICAL_TARGETS), dtype=np.int64)
        output["mixed_motion_count"] = np.asarray(len(probes), dtype=np.int64)
        output["heldout_target_params"] = np.asarray(HORIZONTAL_TARGETS + VERTICAL_TARGETS, dtype=np.float32)
        output["heldout_source_weights"] = np.asarray(probe_sources)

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
    print(f"motion_count={len(probes)} horizontal={len(HORIZONTAL_TARGETS)} vertical={len(VERTICAL_TARGETS)}")
    for index, probe in enumerate(probes):
        start = int(probe["constraint_frames"][0])
        end = int(probe["constraint_frames"][-1])
        vector = probe["dreamcontrol_brush_tip_ref"][end] - probe["dreamcontrol_brush_tip_ref"][start]
        print(f"probe={index} name={probe_names[index]} vector_m={vector.tolist()} sources={probe_sources[index]}")


if __name__ == "__main__":
    main()
