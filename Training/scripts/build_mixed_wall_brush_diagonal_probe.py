#!/usr/bin/env python3
"""Build an isolated two-command diagonal probe from paired mixed priors."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


REQUIRED_FIELDS = (
    "dreamcontrol_root_pos",
    "dreamcontrol_root_rot",
    "dreamcontrol_dof_pos",
    "dreamcontrol_true_wall_points",
    "dreamcontrol_brush_tip_ref",
    "constraint_frames",
    "fps",
)


def _normalized_quaternion_blend(first: np.ndarray, second: np.ndarray, second_weight: float) -> np.ndarray:
    dot = np.sum(first * second, axis=-1, keepdims=True)
    aligned_second = np.where(dot < 0.0, -second, second)
    blended = (1.0 - second_weight) * first + second_weight * aligned_second
    return blended / np.maximum(np.linalg.norm(blended, axis=-1, keepdims=True), 1.0e-8)


def _duplicate(value: np.ndarray) -> np.ndarray:
    return np.stack((value, value), axis=0)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--horizontal-id", type=int, default=101)
    parser.add_argument("--vertical-id", type=int, default=209)
    args = parser.parse_args()

    with np.load(args.input, allow_pickle=False) as source:
        missing = [field for field in REQUIRED_FIELDS if field not in source.files]
        if missing:
            raise KeyError(f"missing required fields: {', '.join(missing)}")

        horizontal_id = args.horizontal_id
        vertical_id = args.vertical_id
        tip = np.asarray(source["dreamcontrol_brush_tip_ref"], dtype=np.float32)
        constraint_frames = np.asarray(source["constraint_frames"], dtype=np.int64)
        stroke_start = int(constraint_frames[horizontal_id, 0])
        stroke_end = int(constraint_frames[horizontal_id, -1])

        horizontal_vector = tip[horizontal_id, stroke_end] - tip[horizontal_id, stroke_start]
        vertical_vector = tip[vertical_id, stroke_end] - tip[vertical_id, stroke_start]
        horizontal_length = float(abs(horizontal_vector[1]))
        vertical_length = float(abs(vertical_vector[2]))
        if horizontal_length <= 1.0e-6 or vertical_length <= 1.0e-6:
            raise ValueError("paired priors do not contain usable horizontal and vertical strokes")

        # Equalize the resulting y/z displacement to create a 45-degree wall-plane stroke.
        vertical_weight = horizontal_length / (horizontal_length + vertical_length)
        horizontal_weight = 1.0 - vertical_weight

        def blend(field: str) -> np.ndarray:
            value = np.asarray(source[field])
            result = horizontal_weight * value[horizontal_id] + vertical_weight * value[vertical_id]
            return _duplicate(result.astype(np.float32))

        output = {
            "dreamcontrol_root_pos": blend("dreamcontrol_root_pos"),
            "dreamcontrol_root_rot": _duplicate(
                _normalized_quaternion_blend(
                    np.asarray(source["dreamcontrol_root_rot"][horizontal_id], dtype=np.float32),
                    np.asarray(source["dreamcontrol_root_rot"][vertical_id], dtype=np.float32),
                    vertical_weight,
                ).astype(np.float32)
            ),
            "dreamcontrol_dof_pos": blend("dreamcontrol_dof_pos"),
            "dreamcontrol_true_wall_points": blend("dreamcontrol_true_wall_points"),
            "dreamcontrol_brush_tip_ref": blend("dreamcontrol_brush_tip_ref"),
            "constraint_frames": _duplicate(constraint_frames[horizontal_id]),
            "fps": np.asarray(source["fps"]),
            "names": np.asarray(("diagonal_45deg_horizontal_command", "diagonal_45deg_vertical_command")),
            "wall_brush_stroke_axis": np.asarray((0, 1), dtype=np.int64),
            "horizontal_motion_count": np.asarray(1, dtype=np.int64),
            "vertical_motion_count": np.asarray(1, dtype=np.int64),
            "mixed_motion_count": np.asarray(2, dtype=np.int64),
            "diagonal_source_motion_ids": np.asarray((horizontal_id, vertical_id), dtype=np.int64),
            "diagonal_blend_weights_hv": np.asarray((horizontal_weight, vertical_weight), dtype=np.float32),
        }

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

    diagonal_tip = output["dreamcontrol_brush_tip_ref"][0]
    diagonal_vector = diagonal_tip[stroke_end] - diagonal_tip[stroke_start]
    angle_deg = float(np.degrees(np.arctan2(diagonal_vector[2], diagonal_vector[1])))
    center_delta = np.linalg.norm(
        (tip[horizontal_id, stroke_start] + tip[horizontal_id, stroke_end]) * 0.5
        - (tip[vertical_id, stroke_start] + tip[vertical_id, stroke_end]) * 0.5
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **output)
    print(f"output={args.output}")
    print(f"source_ids={horizontal_id},{vertical_id}")
    print(f"blend_weights_hv={horizontal_weight:.6f},{vertical_weight:.6f}")
    print(f"source_center_delta_m={center_delta:.6f}")
    print(f"diagonal_vector_m={diagonal_vector.tolist()}")
    print(f"wall_plane_angle_deg={angle_deg:.3f}")


if __name__ == "__main__":
    main()
