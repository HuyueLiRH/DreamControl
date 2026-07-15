#!/usr/bin/env python3
"""Build an unseen 3-horizontal plus 3-vertical crosshatch wall-brush probe."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from build_mixed_wall_brush_heldout_probe import (
    MOTION_FIELDS,
    _blend,
    _blend_quaternions,
    _corner_weights,
)


HORIZONTAL_TARGETS = (
    (0.86, 0.00, 0.47),
    (0.94, 0.00, 0.47),
    (1.02, 0.00, 0.47),
)
VERTICAL_TARGETS = (
    (0.94, -0.0525, 0.47),
    (0.94, -0.0075, 0.47),
    (0.94, 0.0375, 0.47),
)


def _build_family(source, params, root_rot, constraint_frames, targets, offset):
    probes = []
    source_weights = []
    for target in targets:
        if np.any(np.all(np.isclose(params[:, (0, 1, 3)], target, atol=1.0e-6), axis=1)):
            raise ValueError(f"crosshatch target already exists in source data: {target}")
        local_weights = _corner_weights(params, target)
        weighted_ids = [(motion_id + offset, weight) for motion_id, weight in local_weights]
        probe = {field: _blend(np.asarray(source[field]), weighted_ids) for field in MOTION_FIELDS}
        probe["dreamcontrol_root_rot"] = _blend_quaternions(root_rot, weighted_ids)
        probe["constraint_frames"] = constraint_frames[weighted_ids[0][0]].copy()
        probes.append(probe)
        source_weights.append(
            ",".join(f"{motion_id}:{weight:.6f}" for motion_id, weight in weighted_ids if weight > 1.0e-8)
        )
    return probes, source_weights


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    with np.load(args.input, allow_pickle=False) as source:
        horizontal_count = int(np.asarray(source["horizontal_motion_count"]).reshape(()))
        all_params = np.asarray(source["patch_params"], dtype=np.float64)
        root_rot = np.asarray(source["dreamcontrol_root_rot"], dtype=np.float32)
        constraint_frames = np.asarray(source["constraint_frames"], dtype=np.int64)
        horizontal, horizontal_weights = _build_family(
            source,
            all_params[:horizontal_count],
            root_rot,
            constraint_frames,
            HORIZONTAL_TARGETS,
            0,
        )
        vertical, vertical_weights = _build_family(
            source,
            all_params[horizontal_count:],
            root_rot,
            constraint_frames,
            VERTICAL_TARGETS,
            horizontal_count,
        )
        probes = horizontal + vertical

        output = {field: np.stack([probe[field] for probe in probes], axis=0) for field in MOTION_FIELDS}
        output["dreamcontrol_root_rot"] = np.stack(
            [probe["dreamcontrol_root_rot"] for probe in probes], axis=0
        )
        output["constraint_frames"] = np.stack([probe["constraint_frames"] for probe in probes], axis=0)
        output["fps"] = np.asarray(source["fps"])
        output["names"] = np.asarray(
            [f"heldout_crosshatch_horizontal_{index}" for index in range(len(horizontal))]
            + [f"heldout_crosshatch_vertical_{index}" for index in range(len(vertical))]
        )
        output["wall_brush_stroke_axis"] = np.asarray(
            [0] * len(horizontal) + [1] * len(vertical), dtype=np.int64
        )
        output["horizontal_motion_count"] = np.asarray(len(horizontal), dtype=np.int64)
        output["vertical_motion_count"] = np.asarray(len(vertical), dtype=np.int64)
        output["mixed_motion_count"] = np.asarray(len(probes), dtype=np.int64)
        output["heldout_target_params"] = np.asarray(
            HORIZONTAL_TARGETS + VERTICAL_TARGETS, dtype=np.float32
        )
        output["heldout_source_weights"] = np.asarray(horizontal_weights + vertical_weights)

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

    wall_points = output["dreamcontrol_true_wall_points"]
    output["coverage_region_yz"] = np.asarray(
        (
            np.min(wall_points[:, :, 1]),
            np.max(wall_points[:, :, 1]),
            np.min(wall_points[:, :, 2]),
            np.max(wall_points[:, :, 2]),
        ),
        dtype=np.float32,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **output)
    print(f"output={args.output}")
    print(f"motion_count={len(probes)} horizontal={len(horizontal)} vertical={len(vertical)}")
    print(f"coverage_region_yz_m={output['coverage_region_yz'].tolist()}")
    for index, probe in enumerate(probes):
        start = int(probe["constraint_frames"][0])
        end = int(probe["constraint_frames"][-1])
        vector = probe["dreamcontrol_brush_tip_ref"][end] - probe["dreamcontrol_brush_tip_ref"][start]
        print(f"probe={index} vector_m={vector.tolist()}")


if __name__ == "__main__":
    main()
