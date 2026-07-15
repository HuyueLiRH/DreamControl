#!/usr/bin/env python3
"""Offline wall-region coverage planning for the validated brush experts."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from dataclasses import asdict, dataclass, replace
from html import escape
from math import dist, isfinite
from pathlib import Path
from typing import Dict, Mapping, Optional, Sequence, Tuple


class PriorMatchError(ValueError):
    """Raised when no expert prior can safely represent a planned stroke."""


@dataclass(frozen=True)
class ExpertSpec:
    axis: str
    task_id: str
    checkpoint: str
    checkpoint_sha256: str
    prior_file: str
    prior_manifest: str
    deterministic_success: str


EXPERTS = {
    "horizontal": ExpertSpec(
        axis="horizontal",
        task_id=(
            "Isaac-Motion-Tracking-Wall-Brush-NoWallCollision-DreamControl-"
            "KimodoFingertipVelocityMatchedAntiJitter-v0"
        ),
        checkpoint="Training/checkpoints/wall_brush/velocitymatched_accepted102/model_19999.pt",
        checkpoint_sha256="e017edd04524cd31c549347ca8de52a3c3c370a6368a60fa9eece3b4d0812404",
        prior_file=(
            "/project/huyue/src/TrajGen/sample/Wall_Brush_102_Accepted_20260625/"
            "wall_brush_102_prior_references_dreamcontrol_staged250_visual_source_v1.npz"
        ),
        prior_manifest=(
            "Training/checkpoints/wall_brush/velocitymatched_accepted102/"
            "accepted102_prior_manifest.json"
        ),
        deterministic_success="102/102",
    ),
    "vertical": ExpertSpec(
        axis="vertical",
        task_id=(
            "Isaac-Motion-Tracking-Vertical-Wall-Brush-NoWallCollision-DreamControl-"
            "KimodoFingertipVelocityMatchedAntiJitter-v0"
        ),
        checkpoint="Training/checkpoints/wall_brush/velocitymatched_vertical108/model_29998.pt",
        checkpoint_sha256="91f571e68457453a6d1cd78421ce036c544f59fb8ea40313c7f48a5bbbd55232",
        prior_file=(
            "/project/huyue/src/TrajGen/sample/Wall_Brush_OneColumn_108_20260630/"
            "wall_brush_one_column_108_prior_references_dreamcontrol_staged250_visual_source_v1.npz"
        ),
        prior_manifest=(
            "Training/checkpoints/wall_brush/velocitymatched_vertical108/"
            "vertical108_prior_manifest.json"
        ),
        deterministic_success="108/108",
    ),
}


def select_expert(axis: str) -> ExpertSpec:
    try:
        return EXPERTS[axis]
    except KeyError as exc:
        raise ValueError(f"unsupported stroke axis: {axis!r}") from exc


@dataclass(frozen=True)
class RectangleRegion:
    """A wall-local target rectangle and its rasterization preferences."""

    region_id: str
    wall_x: float
    y_min: float
    y_max: float
    z_min: float
    z_max: float
    brush_width: float
    overlap: float
    orientation: str
    start_side: str

    def __post_init__(self):
        numeric = (
            self.wall_x,
            self.y_min,
            self.y_max,
            self.z_min,
            self.z_max,
            self.brush_width,
            self.overlap,
        )
        if not all(isfinite(float(value)) for value in numeric):
            raise ValueError("region values must be finite")
        if self.y_min >= self.y_max:
            raise ValueError("y_min must be smaller than y_max")
        if self.z_min >= self.z_max:
            raise ValueError("z_min must be smaller than z_max")
        if self.brush_width <= 0.0:
            raise ValueError("brush_width must be positive")
        if not 0.0 <= self.overlap < 1.0:
            raise ValueError("overlap must be in [0, 1)")
        valid_start_sides = {
            "horizontal": {"bottom", "top"},
            "vertical": {"left", "right"},
        }
        if self.orientation not in valid_start_sides:
            raise ValueError(f"unsupported stroke orientation: {self.orientation!r}")
        if self.start_side not in valid_start_sides[self.orientation]:
            raise ValueError(
                f"start_side {self.start_side!r} is invalid for {self.orientation} strokes"
            )

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class StrokeCommand:
    """One typed expert-policy invocation in DreamControl wall coordinates."""

    stroke_id: str
    region_id: str
    axis: str
    wall_x: float
    start_yz: Tuple[float, float]
    end_yz: Tuple[float, float]
    brush_width: float
    overlap: float
    matched_prior_id: int
    matched_prior_name: str
    matched_wall_x: float
    matched_start_yz: Tuple[float, float]
    matched_end_yz: Tuple[float, float]
    checkpoint: str
    task_id: str
    prior_file: str

    def to_dict(self) -> Dict[str, object]:
        payload = asdict(self)
        for key in ("start_yz", "end_yz", "matched_start_yz", "matched_end_yz"):
            payload[key] = list(payload[key])
        return payload


def _native(value):
    if hasattr(value, "tolist"):
        return value.tolist()
    return value


def _rounded(values: Sequence[float]) -> list:
    return [round(float(value), 6) for value in values]


def build_prior_manifest_from_arrays(
    arrays: Mapping[str, object],
    *,
    axis: str,
    source_npz: str,
) -> Dict[str, object]:
    """Recover the exact prior-id geometry mapping from NPZ arrays."""

    if axis not in {"horizontal", "vertical"}:
        raise ValueError(f"unsupported stroke axis: {axis!r}")
    names = list(_native(arrays["names"]))
    patch_param_names = list(_native(arrays["patch_param_names"]))
    patch_params = _native(arrays["patch_params"])
    constraint_frames = _native(arrays["constraint_frames"])
    wall_points = _native(arrays["dreamcontrol_true_wall_points"])
    stage_names = list(_native(arrays["stage_frame_names"]))
    stage_ranges = _native(arrays["stage_frame_ranges"])
    if not (len(names) == len(patch_params) == len(constraint_frames) == len(wall_points)):
        raise ValueError("NPZ prior arrays have inconsistent leading dimensions")

    active_index = stage_names.index("active_stroke")
    priors = []
    for prior_id, name in enumerate(names):
        points_xyz = [_rounded(point) for point in wall_points[prior_id]]
        start_xyz, mid_xyz, end_xyz = points_xyz
        if max(abs(point[0] - mid_xyz[0]) for point in points_xyz) > 1.0e-4:
            raise ValueError(f"prior {prior_id} does not lie on one wall plane")
        delta_y = end_xyz[1] - start_xyz[1]
        delta_z = end_xyz[2] - start_xyz[2]
        if axis == "horizontal":
            if abs(delta_z) > 1.0e-4 or abs(delta_y) <= 1.0e-6:
                raise ValueError(f"prior {prior_id} is not horizontal in DreamControl YZ")
            direction = "left_to_right" if delta_y > 0 else "right_to_left"
        else:
            if abs(delta_y) > 1.0e-4 or abs(delta_z) <= 1.0e-6:
                raise ValueError(f"prior {prior_id} is not vertical in DreamControl YZ")
            direction = "bottom_to_top" if delta_z > 0 else "top_to_bottom"
        patch = {
            str(key): round(float(value), 6)
            for key, value in zip(patch_param_names, patch_params[prior_id])
        }
        prior = {
            "prior_id": prior_id,
            "name": str(name),
            "axis": axis,
            "direction": direction,
            "wall_x": mid_xyz[0],
            "start_yz": start_xyz[1:3],
            "mid_yz": mid_xyz[1:3],
            "end_yz": end_xyz[1:3],
            "stroke_span_m": round(dist(start_xyz[1:3], end_xyz[1:3]), 6),
            "constraint_frames": [int(value) for value in constraint_frames[prior_id]],
            "patch_params": patch,
            "wall_points_xyz": points_xyz,
        }
        for source_key, target_key in (
            ("accepted_variants", "accepted_variant"),
            ("review_statuses", "review_status"),
            ("risk_tags", "risk_tag"),
            ("edge_case_mask", "edge_case"),
        ):
            if source_key in arrays:
                values = _native(arrays[source_key])
                value = values[prior_id]
                prior[target_key] = bool(value) if target_key == "edge_case" else str(value)
        priors.append(prior)

    metadata = {}
    for key in ("fps", "source_fps", "episode_length_s", "control_fps", "control_steps_per_episode"):
        if key in arrays:
            value = _native(arrays[key])
            metadata[key] = value.item() if hasattr(value, "item") else value
    return {
        "schema_version": 1,
        "source_npz": source_npz,
        "coordinate_frame": "DreamControl wall plane: x=wall normal, y=horizontal, z=vertical",
        "axis": axis,
        "prior_count": len(priors),
        "patch_param_names": [str(name) for name in patch_param_names],
        "stage_frame_ranges": {
            str(name): [int(value) for value in frame_range]
            for name, frame_range in zip(stage_names, stage_ranges)
        },
        "active_stroke_frame_range": [int(value) for value in stage_ranges[active_index]],
        "metadata": metadata,
        "priors": priors,
    }


def parse_prior_ids(spec: str, *, num_envs: int, total_motions: int) -> list:
    """Resolve the deterministic prior assigned to each evaluation environment."""

    if num_envs <= 0 or total_motions <= 0:
        raise ValueError("num_envs and total_motions must be positive")
    if spec.strip():
        prior_ids = [int(value.strip()) for value in spec.split(",") if value.strip()]
        if len(prior_ids) != num_envs:
            raise ValueError(f"expected exactly {num_envs} prior id(s), got {len(prior_ids)}")
    else:
        prior_ids = [index % total_motions for index in range(num_envs)]
    invalid = [prior_id for prior_id in prior_ids if not 0 <= prior_id < total_motions]
    if invalid:
        raise ValueError(f"prior ids outside [0, {total_motions - 1}]: {invalid}")
    return prior_ids


def resolve_body_index(body_names: Sequence[str], brush_link: str) -> int:
    """Resolve a configured brush link with an actionable asset-contract error."""

    try:
        return list(body_names).index(brush_link)
    except ValueError as exc:
        raise ValueError(
            f"brush link {brush_link!r} is absent from the robot asset; "
            f"available right-side candidates: {[name for name in body_names if 'right_' in name]}"
        ) from exc


def assess_transition_readiness(metrics: Mapping[str, float]) -> Dict[str, object]:
    """Gate direct expert chaining against the next prior's expected start state."""

    checks = {
        "root_height_m": (float(metrics["root_height_m"]) >= 0.65, ">= 0.65 m"),
        "torso_upright_deg": (float(metrics["torso_upright_deg"]) <= 15.0, "<= 15 deg"),
        "root_position_error_to_next_start_m": (
            float(metrics["root_position_error_to_next_start_m"]) <= 0.12,
            "<= 0.12 m",
        ),
        "root_orientation_error_to_next_start_deg": (
            float(metrics["root_orientation_error_to_next_start_deg"]) <= 15.0,
            "<= 15 deg",
        ),
        "mean_joint_error_to_next_start_rad": (
            float(metrics["mean_joint_error_to_next_start_rad"]) <= 0.35,
            "<= 0.35 rad",
        ),
        "brush_tip_error_to_next_start_m": (
            float(metrics["brush_tip_error_to_next_start_m"]) <= 0.20,
            "<= 0.20 m",
        ),
    }
    failed = [name for name, (passed, _) in checks.items() if not passed]
    return {
        "ready_for_direct_chain": not failed,
        "recommended_transition": "direct" if not failed else "stand_reposition",
        "failed_checks": failed,
        "checks": {
            name: {"passed": passed, "threshold": threshold, "value": float(metrics[name])}
            for name, (passed, threshold) in checks.items()
        },
        "stand_reposition_design": {
            "phases": ["recover_to_stand", "stabilize", "reposition_to_next_prior_start", "handoff"],
            "handoff_requires": [
                "upright and root-height gate",
                "joint/root error within next-prior thresholds",
                "feet stable and no illegal collision",
            ],
        },
    }


def build_continuous_execution_audit(
    *,
    segments: Sequence[Mapping[str, object]],
    transition: Mapping[str, object],
    initial_physical_reset_count: int,
    video_files: Sequence[str],
) -> Dict[str, object]:
    """Assess the observable no-reset and single-recording execution contract."""

    state_delta = transition.get("state_delta", {})
    delta_values = {
        "root_position_max_abs_m": float(
            state_delta.get("root_position_max_abs_m", float("inf"))
        ),
        "root_quaternion_max_abs": float(
            state_delta.get("root_quaternion_max_abs", float("inf"))
        ),
        "joint_position_max_abs_rad": float(
            state_delta.get("joint_position_max_abs_rad", float("inf"))
        ),
    }
    state_unchanged = bool(transition.get("physical_state_preserved", False)) and all(
        value <= 1.0e-9 for value in delta_values.values()
    )
    handoff_physical_reset_count = 0 if state_unchanged else 1
    total_physical_reset_count = int(initial_physical_reset_count) + handoff_physical_reset_count
    segment_success = len(segments) >= 2 and all(
        bool(segment.get("segment_success", False)) for segment in segments
    )
    continuous = (
        int(initial_physical_reset_count) == 1
        and handoff_physical_reset_count == 0
        and segment_success
    )
    single_video = len(video_files) == 1
    return {
        "initial_physical_reset_count": int(initial_physical_reset_count),
        "handoff_physical_reset_count": handoff_physical_reset_count,
        "total_physical_reset_count": total_physical_reset_count,
        "reference_clock_reset_at_handoff": bool(
            transition.get("reference_clock_reset", False)
        ),
        "state_delta_at_handoff": delta_values,
        "segment_success": segment_success,
        "continuous_no_reset_between_strokes": continuous,
        "video_files": list(video_files),
        "single_continuous_video": single_video,
        "acceptance_pass": continuous and single_video,
    }


def build_continuous_video_spec(
    *,
    video_folder: str,
    video_name: str,
    steps_per_segment: int,
    segment_count: int,
) -> Dict[str, object]:
    """Describe one uninterrupted recording spanning all expert segments."""

    if steps_per_segment <= 0 or segment_count < 2:
        raise ValueError("continuous video requires at least two positive-length segments")
    if not video_name.strip():
        raise ValueError("video_name must not be empty")
    return {
        "video_folder": str(video_folder),
        "name_prefix": video_name,
        "video_length": int(steps_per_segment) * int(segment_count),
        "step_trigger_step": 0,
        "expected_video_count": 1,
    }


def match_prior(
    *,
    axis: str,
    wall_x: float,
    start_yz: Tuple[float, float],
    end_yz: Tuple[float, float],
    priors: Sequence[Mapping[str, object]],
    tolerance_m: float,
) -> Mapping[str, object]:
    """Return the nearest same-axis prior when every geometric error is in tolerance."""

    candidates = []
    requested = (float(wall_x), *map(float, start_yz), *map(float, end_yz))
    for prior in priors:
        if prior.get("axis") != axis:
            continue
        actual = (
            float(prior["wall_x"]),
            *map(float, prior["start_yz"]),
            *map(float, prior["end_yz"]),
        )
        errors = [abs(left - right) for left, right in zip(requested, actual)]
        if max(errors) <= tolerance_m:
            candidates.append((sum(error * error for error in errors), int(prior["prior_id"]), prior))
    if not candidates:
        raise PriorMatchError(
            f"no {axis} prior matches wall_x={wall_x:.4f}, start_yz={start_yz}, "
            f"end_yz={end_yz} within {tolerance_m:.4f} m"
        )
    return min(candidates, key=lambda item: (item[0], item[1]))[2]


def _cover_centers(low: float, high: float, width: float, overlap: float) -> list:
    radius = width / 2.0
    first = low + radius
    last = high - radius
    if last <= first:
        return [round((low + high) / 2.0, 6)]
    step = width * (1.0 - overlap)
    centers = [first]
    while centers[-1] + step < last - 1.0e-9:
        centers.append(centers[-1] + step)
    if last - centers[-1] > 1.0e-9:
        centers.append(last)
    return [round(value, 6) for value in centers]


def _cover_segments(low: float, high: float, span: float, brush_width: float) -> list:
    radius = brush_width / 2.0
    first_start = low + radius
    last_end = high - radius
    if last_end - first_start <= span:
        center = (low + high) / 2.0
        return [(round(center - span / 2.0, 6), round(center + span / 2.0, 6))]
    starts = [first_start]
    while starts[-1] + 2.0 * span < last_end - 1.0e-9:
        starts.append(starts[-1] + span)
    final_start = last_end - span
    if final_start - starts[-1] > 1.0e-9:
        starts.append(final_start)
    return [(round(start, 6), round(start + span, 6)) for start in starts]


def plan_region(
    region: RectangleRegion,
    *,
    priors: Sequence[Mapping[str, object]],
    tolerance_m: float = 0.025,
) -> list:
    """Rasterize one rectangle and bind every segment to a validated expert prior."""

    expert = select_expert(region.orientation)
    axis_priors = [prior for prior in priors if prior.get("axis") == region.orientation]
    spans = sorted(float(prior["stroke_span_m"]) for prior in axis_priors)
    if not spans:
        raise PriorMatchError(f"no priors are available for axis {region.orientation!r}")
    span = spans[len(spans) // 2]

    if region.orientation == "horizontal":
        cross_centers = _cover_centers(
            region.z_min, region.z_max, region.brush_width, region.overlap
        )
        if region.start_side == "top":
            cross_centers.reverse()
        path_segments = _cover_segments(
            region.y_min, region.y_max, span, region.brush_width
        )
        requested = [
            ((path_start, cross), (path_end, cross))
            for cross in cross_centers
            for path_start, path_end in path_segments
        ]
    else:
        cross_centers = _cover_centers(
            region.y_min, region.y_max, region.brush_width, region.overlap
        )
        if region.start_side == "right":
            cross_centers.reverse()
        path_segments = _cover_segments(
            region.z_min, region.z_max, span, region.brush_width
        )
        requested = [
            ((cross, path_start), (cross, path_end))
            for cross in cross_centers
            for path_start, path_end in path_segments
        ]

    commands = []
    for index, (start_yz, end_yz) in enumerate(requested):
        prior = match_prior(
            axis=region.orientation,
            wall_x=region.wall_x,
            start_yz=start_yz,
            end_yz=end_yz,
            priors=axis_priors,
            tolerance_m=tolerance_m,
        )
        commands.append(
            StrokeCommand(
                stroke_id=f"stroke-{index:03d}",
                region_id=region.region_id,
                axis=region.orientation,
                wall_x=region.wall_x,
                start_yz=tuple(start_yz),
                end_yz=tuple(end_yz),
                brush_width=region.brush_width,
                overlap=region.overlap,
                matched_prior_id=int(prior["prior_id"]),
                matched_prior_name=str(prior["name"]),
                matched_wall_x=float(prior["wall_x"]),
                matched_start_yz=tuple(map(float, prior["start_yz"])),
                matched_end_yz=tuple(map(float, prior["end_yz"])),
                checkpoint=expert.checkpoint,
                task_id=expert.task_id,
                prior_file=expert.prior_file,
            )
        )
    return commands


def _stroke_footprint(command: StrokeCommand) -> Tuple[float, float, float, float]:
    radius = command.brush_width / 2.0
    start_y, start_z = command.matched_start_yz
    end_y, end_z = command.matched_end_yz
    return (
        min(start_y, end_y) - radius,
        max(start_y, end_y) + radius,
        min(start_z, end_z) - radius,
        max(start_z, end_z) + radius,
    )


def measure_coverage(
    regions: Sequence[RectangleRegion],
    commands: Sequence[StrokeCommand],
    *,
    resolution_m: float = 0.002,
) -> Dict[str, float]:
    """Rasterize matched rectangular brush footprints against target rectangles."""

    if not regions:
        raise ValueError("at least one target region is required")
    if resolution_m <= 0.0:
        raise ValueError("resolution_m must be positive")
    footprints = [_stroke_footprint(command) for command in commands]
    all_bounds = [
        (region.y_min, region.y_max, region.z_min, region.z_max) for region in regions
    ] + footprints
    y_min = min(bounds[0] for bounds in all_bounds)
    y_max = max(bounds[1] for bounds in all_bounds)
    z_min = min(bounds[2] for bounds in all_bounds)
    z_max = max(bounds[3] for bounds in all_bounds)
    y_cells = max(1, int((y_max - y_min) / resolution_m + 0.999999))
    z_cells = max(1, int((z_max - z_min) / resolution_m + 0.999999))

    target_cells = 0
    covered_target_cells = 0
    missed_target_cells = 0
    painted_cells = 0
    outside_cells = 0
    overpainted_target_cells = 0
    for y_index in range(y_cells):
        y = y_min + (y_index + 0.5) * resolution_m
        for z_index in range(z_cells):
            z = z_min + (z_index + 0.5) * resolution_m
            in_target = any(
                region.y_min <= y <= region.y_max and region.z_min <= z <= region.z_max
                for region in regions
            )
            paint_count = sum(
                1
                for low_y, high_y, low_z, high_z in footprints
                if low_y <= y <= high_y and low_z <= z <= high_z
            )
            painted = paint_count > 0
            target_cells += int(in_target)
            covered_target_cells += int(in_target and painted)
            missed_target_cells += int(in_target and not painted)
            painted_cells += int(painted)
            outside_cells += int(painted and not in_target)
            overpainted_target_cells += int(in_target and paint_count > 1)

    cell_area = resolution_m * resolution_m
    return {
        "resolution_m": resolution_m,
        "target_area_m2": target_cells * cell_area,
        "covered_target_area_m2": covered_target_cells * cell_area,
        "missed_target_area_m2": missed_target_cells * cell_area,
        "painted_area_m2": painted_cells * cell_area,
        "outside_target_area_m2": outside_cells * cell_area,
        "overpainted_target_area_m2": overpainted_target_cells * cell_area,
        "coverage_ratio": covered_target_cells / target_cells if target_cells else 0.0,
    }


def build_plan(
    regions: Sequence[RectangleRegion],
    *,
    catalogs: Mapping[str, object],
    tolerance_m: float = 0.025,
    coverage_resolution_m: float = 0.002,
    minimum_coverage_ratio: float = 0.95,
) -> Dict[str, object]:
    """Build one deterministic multi-region plan using matched expert geometry."""

    if not regions:
        raise ValueError("at least one region is required")
    wall_x_values = [region.wall_x for region in regions]
    if max(wall_x_values) - min(wall_x_values) > tolerance_m:
        raise ValueError("all regions in one plan must lie on the same wall plane")
    commands = []
    for region in regions:
        if region.orientation not in catalogs:
            raise PriorMatchError(f"missing prior catalog for {region.orientation!r}")
        catalog = catalogs[region.orientation]
        priors = catalog["priors"] if isinstance(catalog, Mapping) else catalog
        commands.extend(plan_region(region, priors=priors, tolerance_m=tolerance_m))
    commands = [replace(command, stroke_id=f"stroke-{index:03d}") for index, command in enumerate(commands)]
    coverage = measure_coverage(regions, commands, resolution_m=coverage_resolution_m)
    if coverage["coverage_ratio"] + 1.0e-12 < minimum_coverage_ratio:
        raise PriorMatchError(
            f"matched priors cover only {coverage['coverage_ratio']:.3%}; "
            f"required {minimum_coverage_ratio:.3%}"
        )
    expert_axes = []
    for command in commands:
        if command.axis not in expert_axes:
            expert_axes.append(command.axis)
    return {
        "schema_version": 1,
        "coordinate_frame": "DreamControl wall plane: x=wall normal, y=horizontal, z=vertical",
        "execution_mode": "reset_between_strokes",
        "regions": [region.to_dict() for region in regions],
        "strokes": [command.to_dict() for command in commands],
        "expert_axes": expert_axes,
        "coverage": coverage,
    }


def dry_run_dispatch(
    plan: Mapping[str, object],
    *,
    catalogs: Mapping[str, object],
    repo_root: Path,
    registered_task_ids=None,
    path_exists=os.path.exists,
) -> Dict[str, object]:
    """Resolve every command at the filesystem/registry boundary without running Isaac."""

    rows = []
    for stroke in plan.get("strokes", []):
        axis = str(stroke.get("axis", ""))
        errors = []
        try:
            expert = select_expert(axis)
        except ValueError as exc:
            expert = None
            errors.append(str(exc))
        if expert is not None:
            if stroke.get("task_id") != expert.task_id:
                errors.append("task_id does not match selected expert")
            if stroke.get("checkpoint") != expert.checkpoint:
                errors.append("checkpoint does not match selected expert")
            if stroke.get("prior_file") != expert.prior_file:
                errors.append("prior_file does not match selected expert")
            checkpoint = Path(str(stroke["checkpoint"]))
            checkpoint = checkpoint if checkpoint.is_absolute() else repo_root / checkpoint
            if not path_exists(str(checkpoint)):
                errors.append(f"checkpoint is missing: {checkpoint}")
            if not path_exists(str(stroke["prior_file"])):
                errors.append(f"prior file is missing: {stroke['prior_file']}")
            if registered_task_ids is not None and expert.task_id not in registered_task_ids:
                errors.append(f"task is not registered: {expert.task_id}")

        catalog = catalogs.get(axis)
        priors = catalog.get("priors", []) if isinstance(catalog, Mapping) else (catalog or [])
        prior = next(
            (entry for entry in priors if int(entry["prior_id"]) == int(stroke.get("matched_prior_id", -1))),
            None,
        )
        if prior is None:
            errors.append(f"prior id is missing from {axis} catalog: {stroke.get('matched_prior_id')}")
        elif str(prior.get("name")) != str(stroke.get("matched_prior_name")):
            errors.append("matched prior name does not agree with catalog")
        rows.append(
            {
                "stroke_id": stroke.get("stroke_id"),
                "axis": axis,
                "task_id": stroke.get("task_id"),
                "checkpoint": stroke.get("checkpoint"),
                "prior_file": stroke.get("prior_file"),
                "prior_id": stroke.get("matched_prior_id"),
                "status": "ready" if not errors else "error",
                "errors": errors,
            }
        )
    return {
        "stroke_count": len(rows),
        "ready_count": sum(row["status"] == "ready" for row in rows),
        "error_count": sum(row["status"] == "error" for row in rows),
        "strokes": rows,
    }


def build_execution_report(
    plan: Mapping[str, object],
    *,
    evals_by_axis: Mapping[str, Mapping[str, object]],
    dry_run_report: Optional[Mapping[str, object]] = None,
    chain_reports: Sequence[Mapping[str, object]] = (),
    videos: Optional[Mapping[str, str]] = None,
) -> Dict[str, object]:
    """Join deterministic per-prior metrics to every planned stroke.

    ``training_milestone_pass`` is the per-stroke success gate. The stricter
    ``acceptance_target_pass`` remains separately visible so a strict shortfall
    can never be hidden by reward, survival, or a visually plausible video.
    """

    termination_fields = {
        "wall_contact_termination_count": "wall_contact_termination",
        "self_collision_termination_count": "self_collision_termination",
        "torso_below_termination_count": "torso_below_termination",
        "torso_angle_termination_count": "torso_angle_termination",
    }
    metric_index = {}
    for axis, payload in evals_by_axis.items():
        for metrics in payload.get("per_prior", []):
            key = (str(axis), int(metrics["prior_id"]))
            if key in metric_index:
                raise ValueError(f"duplicate deterministic metrics for {axis} prior {key[1]}")
            metric_index[key] = metrics

    per_stroke = []
    for stroke in plan.get("strokes", []):
        axis = str(stroke["axis"])
        prior_id = int(stroke["matched_prior_id"])
        metrics = metric_index.get((axis, prior_id))
        failure_reasons = []
        if metrics is None:
            failure_reasons.append("missing_eval_metrics")
            survived = False
            training_pass = False
            strict_pass = False
        else:
            survived = bool(metrics.get("survived", False))
            training_pass = bool(metrics.get("training_milestone_pass", False))
            strict_pass = bool(metrics.get("acceptance_target_pass", False))
            if not survived:
                failure_reasons.append("did_not_survive")
            if not training_pass:
                failure_reasons.append("training_milestone_failed")
            if not strict_pass:
                failure_reasons.append("strict_target_failed")
            for field, reason in termination_fields.items():
                if int(metrics.get(field, 0)) > 0:
                    failure_reasons.append(reason)

        per_stroke.append(
            {
                "stroke_id": stroke.get("stroke_id"),
                "region_id": stroke.get("region_id"),
                "axis": axis,
                "model": stroke.get("checkpoint"),
                "task_id": stroke.get("task_id"),
                "prior_id": prior_id,
                "prior_name": stroke.get("matched_prior_name"),
                "survived": survived,
                "stroke_success": survived and training_pass,
                "strict_target_pass": strict_pass,
                "failure_reasons": failure_reasons,
                "metrics": metrics,
            }
        )

    evaluated = [row for row in per_stroke if row["metrics"] is not None]
    termination_totals = {
        field: sum(int(row["metrics"].get(field, 0)) for row in evaluated)
        for field in termination_fields
    }
    continuity = [
        {
            "diagnostic": report.get("diagnostic"),
            "stroke_sequence": [
                {"axis": segment.get("axis"), "prior_id": segment.get("source_prior_id")}
                for segment in report.get("segments", [])
            ],
            "physical_state_preserved": report.get("transition", {}).get(
                "physical_state_preserved"
            ),
            "direct_chain_success": bool(report.get("direct_chain_success", False)),
            "requires_transition_controller": bool(
                report.get("requires_transition_controller", True)
            ),
            "recommended_transition": report.get("recommended_transition"),
            "transition": report.get("transition"),
            "segments": report.get("segments", []),
            "continuous_execution_audit": report.get("continuous_execution_audit"),
            "video": report.get("video"),
        }
        for report in chain_reports
    ]
    stroke_count = len(per_stroke)
    stroke_success_count = sum(bool(row["stroke_success"]) for row in per_stroke)
    strict_target_count = sum(bool(row["strict_target_pass"]) for row in per_stroke)
    termination_count = sum(termination_totals.values())
    dry_run_errors = int(dry_run_report.get("error_count", 0)) if dry_run_report else None
    direct_chain_success_count = sum(row["direct_chain_success"] for row in continuity)
    continuous_no_reset_acceptance_count = sum(
        bool((row.get("continuous_execution_audit") or {}).get("acceptance_pass", False))
        for row in continuity
    )
    overall_pass = (
        len(evaluated) == stroke_count
        and stroke_success_count == stroke_count
        and termination_count == 0
        and dry_run_errors in (None, 0)
    )
    return {
        "schema_version": 1,
        "acceptance_basis": {
            "stroke_success": "survived and deterministic training_milestone_pass",
            "strict_target": "deterministic acceptance_target_pass, reported separately",
            "visual_evidence": "supporting evidence only; never a success gate",
        },
        "summary": {
            "stroke_count": stroke_count,
            "evaluated_stroke_count": len(evaluated),
            "stroke_success_count": stroke_success_count,
            "strict_target_count": strict_target_count,
            "missing_eval_count": stroke_count - len(evaluated),
            "planner_coverage_ratio": float(
                plan.get("coverage", {}).get("coverage_ratio", 0.0)
            ),
            "termination_totals": termination_totals,
            "termination_count": termination_count,
            "dry_run_error_count": dry_run_errors,
            "continuity_diagnostic_count": len(continuity),
            "direct_chain_success_count": direct_chain_success_count,
            "continuous_no_reset_acceptance_count": continuous_no_reset_acceptance_count,
            "transition_controller_required_by_evidence": any(
                row["requires_transition_controller"] for row in continuity
            ),
            "overall_pass": overall_pass,
        },
        "per_stroke": per_stroke,
        "dry_run": dry_run_report,
        "continuity_diagnostics": continuity,
        "videos": dict(videos or {}),
    }


def render_plan_svg(plan: Mapping[str, object], output: Path) -> None:
    """Render target rectangles and matched strokes as a dependency-free SVG."""

    regions = list(plan.get("regions", []))
    strokes = list(plan.get("strokes", []))
    if not regions:
        raise ValueError("plan has no regions to render")
    y_values = [float(value) for region in regions for value in (region["y_min"], region["y_max"])]
    z_values = [float(value) for region in regions for value in (region["z_min"], region["z_max"])]
    for stroke in strokes:
        y_values.extend(float(point[0]) for point in (stroke["matched_start_yz"], stroke["matched_end_yz"]))
        z_values.extend(float(point[1]) for point in (stroke["matched_start_yz"], stroke["matched_end_yz"]))
    y_min, y_max = min(y_values), max(y_values)
    z_min, z_max = min(z_values), max(z_values)
    pad = max(0.02, 0.05 * max(y_max - y_min, z_max - z_min))
    y_min, y_max = y_min - pad, y_max + pad
    z_min, z_max = z_min - pad, z_max + pad
    canvas_width, canvas_height, margin = 1000.0, 700.0, 80.0
    scale = min(
        (canvas_width - 2.0 * margin) / max(y_max - y_min, 1.0e-6),
        (canvas_height - 2.0 * margin) / max(z_max - z_min, 1.0e-6),
    )

    def xy(y_value, z_value):
        return (
            margin + (float(y_value) - y_min) * scale,
            canvas_height - margin - (float(z_value) - z_min) * scale,
        )

    coverage_ratio = float(plan.get("coverage", {}).get("coverage_ratio", 0.0))
    elements = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="700" viewBox="0 0 1000 700">',
        "<defs>",
        '<marker id="arrow-h" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0,0 L8,4 L0,8 z" fill="#2563eb"/></marker>',
        '<marker id="arrow-v" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0,0 L8,4 L0,8 z" fill="#dc2626"/></marker>',
        "</defs>",
        '<rect width="1000" height="700" fill="#fafafa"/>',
        f'<text x="80" y="38" font-family="sans-serif" font-size="24" font-weight="700">Wall-brush coverage plan · {coverage_ratio:.2%}</text>',
        '<text x="80" y="64" font-family="sans-serif" font-size="14" fill="#475569">DreamControl wall frame: y horizontal, z vertical · blue=horizontal expert · red=vertical expert</text>',
    ]
    for region in regions:
        left, bottom = xy(region["y_min"], region["z_min"])
        right, top = xy(region["y_max"], region["z_max"])
        elements.append(
            f'<rect x="{left:.2f}" y="{top:.2f}" width="{right-left:.2f}" height="{bottom-top:.2f}" '
            'fill="#e2e8f0" fill-opacity="0.65" stroke="#334155" stroke-width="2"/>'
        )
        elements.append(
            f'<text x="{left+6:.2f}" y="{top+18:.2f}" font-family="sans-serif" font-size="13" fill="#0f172a">'
            f'{escape(str(region.get("region_id", "region")))}</text>'
        )
    for index, stroke in enumerate(strokes):
        start = xy(*stroke["matched_start_yz"])
        end = xy(*stroke["matched_end_yz"])
        horizontal = stroke["axis"] == "horizontal"
        color = "#2563eb" if horizontal else "#dc2626"
        marker = "arrow-h" if horizontal else "arrow-v"
        short_axis = "H" if horizontal else "V"
        label = f'{stroke["stroke_id"]} {short_axis} prior {stroke["matched_prior_id"]}'
        elements.append(
            f'<line x1="{start[0]:.2f}" y1="{start[1]:.2f}" x2="{end[0]:.2f}" y2="{end[1]:.2f}" '
            f'stroke="{color}" stroke-width="6" stroke-linecap="round" marker-end="url(#{marker})"/>'
        )
        label_x = (start[0] + end[0]) / 2.0 + 6.0
        label_y = (start[1] + end[1]) / 2.0 - 8.0 - (index % 2) * 14.0
        elements.append(
            f'<text x="{label_x:.2f}" y="{label_y:.2f}" font-family="monospace" font-size="12" fill="{color}">'
            f'{escape(label)}</text>'
        )
    elements.extend(
        [
            '<line x1="80" y1="620" x2="920" y2="620" stroke="#64748b" stroke-width="1"/>',
            '<line x1="80" y1="620" x2="80" y2="80" stroke="#64748b" stroke-width="1"/>',
            '<text x="925" y="625" font-family="sans-serif" font-size="14">+y</text>',
            '<text x="68" y="74" font-family="sans-serif" font-size="14">+z</text>',
            "</svg>",
        ]
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(elements) + "\n", encoding="utf-8")


def build_prior_manifest(npz_path: Path, *, axis: str) -> Dict[str, object]:
    """Load one real NPZ and return its deterministic prior geometry manifest."""

    try:
        import numpy as np
    except ImportError as exc:
        raise RuntimeError("manifest generation requires numpy") from exc
    with np.load(npz_path, allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in archive.files}
    manifest = build_prior_manifest_from_arrays(
        arrays,
        axis=axis,
        source_npz=str(npz_path),
    )
    digest = hashlib.sha256()
    with npz_path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    manifest["source_npz_sha256"] = digest.hexdigest()
    return manifest


def _read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _manifest_path(axis: str) -> Path:
    repo_root = Path(__file__).resolve().parents[2]
    return repo_root / select_expert(axis).prior_manifest


def _cli_manifest(args) -> int:
    manifest = build_prior_manifest(Path(args.npz), axis=args.axis)
    _write_json(Path(args.output), manifest)
    print(f"wrote {args.output} ({manifest['prior_count']} priors)")
    return 0


def _cli_plan(args) -> int:
    config = _read_json(Path(args.input))
    regions = [RectangleRegion(**region) for region in config["regions"]]
    needed_axes = {region.orientation for region in regions}
    manifest_args = {
        "horizontal": args.horizontal_manifest,
        "vertical": args.vertical_manifest,
    }
    catalogs = {
        axis: _read_json(Path(manifest_args[axis]) if manifest_args[axis] else _manifest_path(axis))
        for axis in needed_axes
    }
    plan = build_plan(
        regions,
        catalogs=catalogs,
        tolerance_m=float(config.get("match_tolerance_m", 0.025)),
        coverage_resolution_m=float(config.get("coverage_resolution_m", 0.002)),
        minimum_coverage_ratio=float(config.get("minimum_coverage_ratio", 0.95)),
    )
    plan["input_schema_version"] = config.get("schema_version", 1)
    plan["catalogs"] = {
        axis: {
            "source_npz": catalog.get("source_npz"),
            "source_npz_sha256": catalog.get("source_npz_sha256"),
            "prior_count": catalog.get("prior_count", len(catalog.get("priors", []))),
        }
        for axis, catalog in catalogs.items()
    }
    _write_json(Path(args.output), plan)
    if args.svg:
        render_plan_svg(plan, Path(args.svg))
    print(
        f"wrote {args.output}: {len(plan['strokes'])} strokes, "
        f"coverage={plan['coverage']['coverage_ratio']:.2%}"
    )
    return 0


def _cli_dry_run(args) -> int:
    plan = _read_json(Path(args.plan))
    needed_axes = set(plan.get("expert_axes", [])) or {stroke["axis"] for stroke in plan.get("strokes", [])}
    manifest_args = {
        "horizontal": args.horizontal_manifest,
        "vertical": args.vertical_manifest,
    }
    catalogs = {
        axis: _read_json(Path(manifest_args[axis]) if manifest_args[axis] else _manifest_path(axis))
        for axis in needed_axes
    }
    registered = set(args.registered_task_id) if args.registered_task_id else None
    report = dry_run_dispatch(
        plan,
        catalogs=catalogs,
        repo_root=Path(args.repo_root).resolve(),
        registered_task_ids=registered,
    )
    _write_json(Path(args.output), report)
    print(
        f"wrote {args.output}: ready={report['ready_count']} errors={report['error_count']}"
    )
    return 0 if report["error_count"] == 0 else 2


def _cli_report(args) -> int:
    evals_by_axis = {}
    for axis, path in (
        ("horizontal", args.horizontal_eval),
        ("vertical", args.vertical_eval),
    ):
        if path:
            evals_by_axis[axis] = _read_json(Path(path))
    videos = {}
    for item in args.video:
        if "=" not in item:
            raise ValueError(f"video must use LABEL=PATH syntax: {item!r}")
        label, path = item.split("=", 1)
        if not label or not path:
            raise ValueError(f"video must use non-empty LABEL=PATH syntax: {item!r}")
        videos[label] = path
    report = build_execution_report(
        _read_json(Path(args.plan)),
        evals_by_axis=evals_by_axis,
        dry_run_report=_read_json(Path(args.dry_run)) if args.dry_run else None,
        chain_reports=[_read_json(Path(path)) for path in args.chain_report],
        videos=videos,
    )
    _write_json(Path(args.output), report)
    summary = report["summary"]
    print(
        f"wrote {args.output}: success={summary['stroke_success_count']}/"
        f"{summary['stroke_count']} strict={summary['strict_target_count']}/"
        f"{summary['stroke_count']} coverage={summary['planner_coverage_ratio']:.2%}"
    )
    return 0 if summary["overall_pass"] else 2


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    manifest_parser = subparsers.add_parser("manifest", help="recover prior-id geometry from one NPZ")
    manifest_parser.add_argument("--npz", required=True)
    manifest_parser.add_argument("--axis", required=True, choices=("horizontal", "vertical"))
    manifest_parser.add_argument("--output", required=True)
    manifest_parser.set_defaults(handler=_cli_manifest)

    plan_parser = subparsers.add_parser("plan", help="build planner JSON and coverage SVG")
    plan_parser.add_argument("--input", required=True, help="rectangle-region JSON")
    plan_parser.add_argument("--horizontal-manifest")
    plan_parser.add_argument("--vertical-manifest")
    plan_parser.add_argument("--output", required=True)
    plan_parser.add_argument("--svg")
    plan_parser.set_defaults(handler=_cli_plan)

    dry_parser = subparsers.add_parser("dry-run", help="validate every dispatcher resolution")
    dry_parser.add_argument("--plan", required=True)
    dry_parser.add_argument("--repo-root", required=True)
    dry_parser.add_argument("--horizontal-manifest")
    dry_parser.add_argument("--vertical-manifest")
    dry_parser.add_argument("--registered-task-id", action="append", default=[])
    dry_parser.add_argument("--output", required=True)
    dry_parser.set_defaults(handler=_cli_dry_run)

    report_parser = subparsers.add_parser(
        "report", help="join deterministic metrics to every planned stroke"
    )
    report_parser.add_argument("--plan", required=True)
    report_parser.add_argument("--horizontal-eval")
    report_parser.add_argument("--vertical-eval")
    report_parser.add_argument("--dry-run")
    report_parser.add_argument("--chain-report", action="append", default=[])
    report_parser.add_argument("--video", action="append", default=[], help="LABEL=PATH")
    report_parser.add_argument("--output", required=True)
    report_parser.set_defaults(handler=_cli_report)
    return parser


def main(argv=None) -> int:
    args = _build_parser().parse_args(argv)
    return int(args.handler(args))


if __name__ == "__main__":
    raise SystemExit(main())
