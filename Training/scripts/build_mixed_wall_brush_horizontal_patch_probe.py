#!/usr/bin/env python3
"""Build five unseen horizontal strokes that cover one continuous wall patch."""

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


PATCH_TARGETS = (
    (0.86, 0.00, 0.47),
    (0.90, 0.00, 0.47),
    (0.94, 0.00, 0.47),
    (0.98, 0.00, 0.47),
    (1.02, 0.00, 0.47),
)
BRUSH_WIDTH_M = 0.05
OVERLAP = 0.20


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    with np.load(args.input, allow_pickle=False) as source:
        horizontal_count = int(np.asarray(source["horizontal_motion_count"]).reshape(()))
        params = np.asarray(source["patch_params"][:horizontal_count], dtype=np.float64)
        root_rot = np.asarray(source["dreamcontrol_root_rot"], dtype=np.float32)
        constraint_frames = np.asarray(source["constraint_frames"], dtype=np.int64)
        probes = []
        source_weights = []
        for target in PATCH_TARGETS:
            if np.any(np.all(np.isclose(params[:, (0, 1, 3)], target, atol=1.0e-6), axis=1)):
                raise ValueError(f"patch target already exists in source data: {target}")
            weighted_ids = _corner_weights(params, target)
            probe = {field: _blend(np.asarray(source[field]), weighted_ids) for field in MOTION_FIELDS}
            probe["dreamcontrol_root_rot"] = _blend_quaternions(root_rot, weighted_ids)
            probe["constraint_frames"] = constraint_frames[weighted_ids[0][0]].copy()
            probes.append(probe)
            source_weights.append(
                ",".join(f"{motion_id}:{weight:.6f}" for motion_id, weight in weighted_ids if weight > 1.0e-8)
            )

        output = {field: np.stack([probe[field] for probe in probes], axis=0) for field in MOTION_FIELDS}
        output["dreamcontrol_root_rot"] = np.stack(
            [probe["dreamcontrol_root_rot"] for probe in probes], axis=0
        )
        output["constraint_frames"] = np.stack([probe["constraint_frames"] for probe in probes], axis=0)
        output["fps"] = np.asarray(source["fps"])
        output["names"] = np.asarray(
            [f"heldout_patch_horizontal_row_{index}_z_{target[0]:.4f}" for index, target in enumerate(PATCH_TARGETS)]
        )
        output["wall_brush_stroke_axis"] = np.zeros(len(PATCH_TARGETS), dtype=np.int64)
        output["horizontal_motion_count"] = np.asarray(len(PATCH_TARGETS), dtype=np.int64)
        output["vertical_motion_count"] = np.asarray(0, dtype=np.int64)
        output["mixed_motion_count"] = np.asarray(len(PATCH_TARGETS), dtype=np.int64)
        output["heldout_target_params"] = np.asarray(PATCH_TARGETS, dtype=np.float32)
        output["heldout_source_weights"] = np.asarray(source_weights)
        output["coverage_brush_width_m"] = np.asarray(BRUSH_WIDTH_M, dtype=np.float32)
        output["coverage_overlap"] = np.asarray(OVERLAP, dtype=np.float32)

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
    y_min = float(np.min(wall_points[:, :, 1]) - BRUSH_WIDTH_M * 0.5)
    y_max = float(np.max(wall_points[:, :, 1]) + BRUSH_WIDTH_M * 0.5)
    z_min = float(np.min(wall_points[:, :, 2]) - BRUSH_WIDTH_M * 0.5)
    z_max = float(np.max(wall_points[:, :, 2]) + BRUSH_WIDTH_M * 0.5)
    output["coverage_region_yz"] = np.asarray((y_min, y_max, z_min, z_max), dtype=np.float32)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **output)
    print(f"output={args.output}")
    print(f"motion_count={len(probes)}")
    print(f"coverage_region_yz_m={[y_min, y_max, z_min, z_max]}")
    for index, probe in enumerate(probes):
        start = int(probe["constraint_frames"][0])
        end = int(probe["constraint_frames"][-1])
        vector = probe["dreamcontrol_brush_tip_ref"][end] - probe["dreamcontrol_brush_tip_ref"][start]
        print(f"row={index} target={PATCH_TARGETS[index]} vector_m={vector.tolist()}")


if __name__ == "__main__":
    main()
