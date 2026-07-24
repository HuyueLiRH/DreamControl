#!/usr/bin/env python3
"""Convert one mixed wall-brush area-plan station into a DreamControl prior bundle."""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np

from build_mixed_wall_brush_heldout_probe import MOTION_FIELDS, _blend, _blend_quaternions


PARAMETER_COLUMNS = (0, 1, 3)


def _axis_weights(values: np.ndarray, target: float):
    unique = np.unique(values.astype(np.float64))
    exact = unique[np.isclose(unique, target, atol=1.0e-6)]
    if exact.size:
        return [(float(exact[0]), 1.0)]
    lower = unique[unique < target]
    upper = unique[unique > target]
    if lower.size == 0 or upper.size == 0:
        raise ValueError(f"target {target} is outside interpolation range {unique.tolist()}")
    low = float(lower[-1])
    high = float(upper[0])
    blend = (target - low) / (high - low)
    return [(low, 1.0 - blend), (high, blend)]


def _inclusive_corner_weights(params: np.ndarray, target):
    choices = [
        _axis_weights(params[:, column], value)
        for column, value in zip(PARAMETER_COLUMNS, target)
    ]
    weighted_ids = []
    for corner in itertools.product(*choices):
        values = tuple(item[0] for item in corner)
        weight = float(np.prod([item[1] for item in corner]))
        matches = np.ones(len(params), dtype=bool)
        for column, value in zip(PARAMETER_COLUMNS, values):
            matches &= np.isclose(params[:, column], value, atol=1.0e-6)
        ids = np.flatnonzero(matches)
        if len(ids) != 1:
            raise ValueError(f"expected one source motion for interpolation corner {values}, got {ids.tolist()}")
        weighted_ids.append((int(ids[0]), weight))
    return weighted_ids


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Mixed 102H+108V training bundle.")
    parser.add_argument("plan", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--station-index", type=int, default=0)
    args = parser.parse_args()

    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    stations = plan["stations"]
    if not 0 <= args.station_index < len(stations):
        raise ValueError(f"station index {args.station_index} outside [0, {len(stations) - 1}]")
    station = stations[args.station_index]
    strokes = station["strokes"]
    axes = [stroke["axis"] for stroke in strokes]
    if axes != sorted(axes, key=lambda axis: 0 if axis == "horizontal" else 1):
        raise ValueError("plan station must place horizontal strokes before vertical strokes")

    with np.load(args.input, allow_pickle=False) as source:
        source_horizontal_count = int(np.asarray(source["horizontal_motion_count"]).reshape(()))
        params = np.asarray(source["patch_params"], dtype=np.float64)
        root_rot = np.asarray(source["dreamcontrol_root_rot"], dtype=np.float32)
        constraint_frames = np.asarray(source["constraint_frames"], dtype=np.int64)
        probes = []
        source_weights = []
        for stroke in strokes:
            axis = stroke["axis"]
            target = tuple(float(value) for value in stroke["target_params_p0_p1_wall_x"])
            if axis == "horizontal":
                family_params = params[:source_horizontal_count]
                offset = 0
            elif axis == "vertical":
                family_params = params[source_horizontal_count:]
                offset = source_horizontal_count
            else:
                raise ValueError(f"unsupported stroke axis {axis!r}")
            local_weights = _inclusive_corner_weights(family_params, target)
            weighted_ids = [(motion_id + offset, weight) for motion_id, weight in local_weights]
            probe = {field: _blend(np.asarray(source[field]), weighted_ids) for field in MOTION_FIELDS}
            probe["dreamcontrol_root_rot"] = _blend_quaternions(root_rot, weighted_ids)
            probe["constraint_frames"] = constraint_frames[weighted_ids[0][0]].copy()
            probes.append(probe)
            source_weights.append(
                ",".join(
                    f"{motion_id}:{weight:.6f}"
                    for motion_id, weight in weighted_ids
                    if weight > 1.0e-8
                )
            )

        output = {field: np.stack([probe[field] for probe in probes], axis=0) for field in MOTION_FIELDS}
        output["dreamcontrol_root_rot"] = np.stack(
            [probe["dreamcontrol_root_rot"] for probe in probes], axis=0
        )
        output["constraint_frames"] = np.stack(
            [probe["constraint_frames"] for probe in probes], axis=0
        )
        output["fps"] = np.asarray(source["fps"])
        output["names"] = np.asarray([stroke["stroke_id"] for stroke in strokes])
        output["wall_brush_stroke_axis"] = np.asarray(
            [0 if axis == "horizontal" else 1 for axis in axes], dtype=np.int64
        )
        horizontal_count = axes.count("horizontal")
        output["horizontal_motion_count"] = np.asarray(horizontal_count, dtype=np.int64)
        output["vertical_motion_count"] = np.asarray(axes.count("vertical"), dtype=np.int64)
        output["mixed_motion_count"] = np.asarray(len(strokes), dtype=np.int64)
        output["planner_target_params"] = np.asarray(
            [stroke["target_params_p0_p1_wall_x"] for stroke in strokes], dtype=np.float32
        )
        output["planner_source_weights"] = np.asarray(source_weights)
        output["planner_station_index"] = np.asarray(args.station_index, dtype=np.int64)
        output["planner_base_y_m"] = np.asarray(station["base_y_m"], dtype=np.float32)
        output["planner_source_plan"] = np.asarray(str(args.plan))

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

    endpoint_errors = []
    for probe, stroke in zip(probes, strokes):
        points = probe["dreamcontrol_true_wall_points"]
        requested = np.asarray(
            (
                (float(stroke["target_params_p0_p1_wall_x"][2]), *stroke["local_start_yz"]),
                (float(stroke["target_params_p0_p1_wall_x"][2]), *stroke["local_end_yz"]),
            ),
            dtype=np.float32,
        )
        endpoint_errors.append(
            max(float(np.linalg.norm(points[0] - requested[0])), float(np.linalg.norm(points[-1] - requested[-1])))
        )
    if max(endpoint_errors, default=0.0) > 0.02:
        raise ValueError(f"planned prior endpoint error exceeds 2 cm: {endpoint_errors}")
    output["planner_endpoint_errors_m"] = np.asarray(endpoint_errors, dtype=np.float32)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **output)
    print(f"output={args.output}")
    print(
        f"station={args.station_index} motions={len(strokes)} horizontal={horizontal_count} "
        f"vertical={axes.count('vertical')} max_endpoint_error_m={max(endpoint_errors, default=0.0):.6f}"
    )


if __name__ == "__main__":
    main()
