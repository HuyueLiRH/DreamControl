#!/usr/bin/env python3
"""Plan wall-area coverage for the validated DreamControl mixed brush policy."""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple


MIXED_TASK_ID = (
    "Isaac-Motion-Tracking-Mixed-Clean-Commanded-Wall-Brush-NoWallCollision-"
    "DreamControl-KimodoFingertipVelocityMatchedAntiJitter-v0"
)
MIXED_CHECKPOINT = (
    "/project/huyue/src/DreamControl/Training/logs/rsl_rl/g1/"
    "mixed_clean_commanded_two_teacher_dagger_epsfixed_round1_20260710/model_0.pt"
)


@dataclass(frozen=True)
class WallRegion:
    region_id: str
    wall_x: float
    y_min: float
    y_max: float
    z_min: float
    z_max: float

    def __post_init__(self) -> None:
        values = (self.wall_x, self.y_min, self.y_max, self.z_min, self.z_max)
        if not all(math.isfinite(value) for value in values):
            raise ValueError("wall-region values must be finite")
        if self.y_min >= self.y_max:
            raise ValueError("y_min must be smaller than y_max")
        if self.z_min >= self.z_max:
            raise ValueError("z_min must be smaller than z_max")


@dataclass(frozen=True)
class PlannerConfig:
    brush_width: float = 0.05
    overlap: float = 0.20
    horizontal_span: float = 0.15
    vertical_span: float = 0.24
    max_station_width: float = 0.15
    vertical_reach_min: float = 0.835
    vertical_reach_max: float = 1.045
    wall_x_min: float = 0.41
    wall_x_max: float = 0.49
    coverage_resolution: float = 0.002
    max_direct_horizontal_strokes: int = 5
    max_direct_vertical_strokes: int = 2

    def __post_init__(self) -> None:
        if self.brush_width <= 0.0:
            raise ValueError("brush_width must be positive")
        if not 0.0 <= self.overlap < 1.0:
            raise ValueError("overlap must be in [0, 1)")
        if min(self.horizontal_span, self.vertical_span, self.max_station_width) <= 0.0:
            raise ValueError("stroke and station spans must be positive")
        if self.coverage_resolution <= 0.0:
            raise ValueError("coverage_resolution must be positive")
        if min(self.max_direct_horizontal_strokes, self.max_direct_vertical_strokes) <= 0:
            raise ValueError("direct-chain stroke limits must be positive")


def _cover_centers(low: float, high: float, width: float, overlap: float) -> List[float]:
    radius = width / 2.0
    first = low + radius
    last = high - radius
    if last <= first:
        return [(low + high) / 2.0]
    step = width * (1.0 - overlap)
    centers = [first]
    while centers[-1] + step < last - 1.0e-9:
        centers.append(centers[-1] + step)
    if last - centers[-1] > 1.0e-9:
        centers.append(last)
    return centers


def _partition_axis(low: float, high: float, max_span: float) -> List[Tuple[float, float]]:
    count = max(1, int(math.ceil((high - low) / max_span - 1.0e-9)))
    width = (high - low) / count
    return [(low + index * width, low + (index + 1) * width) for index in range(count)]


def _stroke(
    *,
    station_index: int,
    sequence_index: int,
    axis: str,
    wall_x: float,
    base_y: float,
    local_start: Tuple[float, float],
    local_end: Tuple[float, float],
    target_params: Tuple[float, float, float],
) -> Dict[str, object]:
    return {
        "stroke_id": f"station-{station_index:02d}-stroke-{sequence_index:03d}",
        "station_index": station_index,
        "sequence_index": sequence_index,
        "axis": axis,
        "local_start_yz": list(local_start),
        "local_end_yz": list(local_end),
        "global_start_yz": [local_start[0] + base_y, local_start[1]],
        "global_end_yz": [local_end[0] + base_y, local_end[1]],
        "target_params_p0_p1_wall_x": list(target_params),
        "task_id": MIXED_TASK_ID,
        "checkpoint": MIXED_CHECKPOINT,
        "physical_reset_before_stroke": sequence_index == 0 and station_index == 0,
    }


def _station_strokes(
    *,
    station_index: int,
    base_y: float,
    local_y_min: float,
    local_y_max: float,
    z_min: float,
    z_max: float,
    wall_x: float,
    config: PlannerConfig,
    mode: str,
) -> Tuple[str, List[Dict[str, object]], bool]:
    horizontal_centers = _cover_centers(z_min, z_max, config.brush_width, config.overlap)
    vertical_centers = _cover_centers(local_y_min, local_y_max, config.brush_width, config.overlap)
    if mode == "auto":
        candidates = []
        if len(horizontal_centers) <= config.max_direct_horizontal_strokes:
            candidates.append((len(horizontal_centers), "horizontal"))
        if len(vertical_centers) <= config.max_direct_vertical_strokes:
            candidates.append((len(vertical_centers), "vertical"))
        if not candidates:
            raise ValueError("region needs more consecutive strokes than the validated direct-chain limits")
        selected_mode = min(candidates)[1]
    else:
        selected_mode = mode

    strokes: List[Dict[str, object]] = []
    center_y = (local_y_min + local_y_max) / 2.0
    center_z = (z_min + z_max) / 2.0
    if selected_mode in {"horizontal", "crosshatch"}:
        for z in horizontal_centers:
            strokes.append(
                _stroke(
                    station_index=station_index,
                    sequence_index=len(strokes),
                    axis="horizontal",
                    wall_x=wall_x,
                    base_y=base_y,
                    local_start=(center_y - config.horizontal_span / 2.0, z),
                    local_end=(center_y + config.horizontal_span / 2.0, z),
                    target_params=(z, center_y, wall_x),
                )
            )
    if selected_mode in {"vertical", "crosshatch"}:
        for y in vertical_centers:
            strokes.append(
                _stroke(
                    station_index=station_index,
                    sequence_index=len(strokes),
                    axis="vertical",
                    wall_x=wall_x,
                    base_y=base_y,
                    local_start=(y, center_z - config.vertical_span / 2.0),
                    local_end=(y, center_z + config.vertical_span / 2.0),
                    target_params=(center_z, y, wall_x),
                )
            )
    horizontal_count = sum(stroke["axis"] == "horizontal" for stroke in strokes)
    vertical_count = sum(stroke["axis"] == "vertical" for stroke in strokes)
    direct_chain_limit_pass = (
        horizontal_count <= config.max_direct_horizontal_strokes
        and vertical_count <= config.max_direct_vertical_strokes
    )
    return selected_mode, strokes, direct_chain_limit_pass


def _footprint(stroke: Dict[str, object], brush_width: float) -> Tuple[float, float, float, float]:
    start_y, start_z = stroke["global_start_yz"]
    end_y, end_z = stroke["global_end_yz"]
    radius = brush_width / 2.0
    return (
        min(start_y, end_y) - radius,
        max(start_y, end_y) + radius,
        min(start_z, end_z) - radius,
        max(start_z, end_z) + radius,
    )


def _measure_coverage(
    region: WallRegion,
    strokes: Sequence[Dict[str, object]],
    config: PlannerConfig,
) -> Dict[str, float]:
    footprints = [_footprint(stroke, config.brush_width) for stroke in strokes]
    y_cells = max(1, int(math.ceil((region.y_max - region.y_min) / config.coverage_resolution)))
    z_cells = max(1, int(math.ceil((region.z_max - region.z_min) / config.coverage_resolution)))
    covered = 0
    overpainted = 0
    for y_index in range(y_cells):
        y = region.y_min + (y_index + 0.5) * (region.y_max - region.y_min) / y_cells
        for z_index in range(z_cells):
            z = region.z_min + (z_index + 0.5) * (region.z_max - region.z_min) / z_cells
            count = sum(
                low_y <= y <= high_y and low_z <= z <= high_z
                for low_y, high_y, low_z, high_z in footprints
            )
            covered += int(count > 0)
            overpainted += int(count > 1)
    total = y_cells * z_cells
    return {
        "resolution_m": config.coverage_resolution,
        "target_area_m2": (region.y_max - region.y_min) * (region.z_max - region.z_min),
        "coverage_ratio": covered / total,
        "missed_ratio": (total - covered) / total,
        "overpaint_ratio": overpainted / total,
    }


def build_area_plan(region: WallRegion, config: PlannerConfig, *, mode: str = "auto") -> Dict[str, object]:
    if mode not in {"auto", "horizontal", "vertical", "crosshatch"}:
        raise ValueError(f"unsupported planning mode: {mode!r}")
    if not config.wall_x_min <= region.wall_x <= config.wall_x_max:
        raise ValueError(
            f"wall_x {region.wall_x:.3f} is outside trained range "
            f"[{config.wall_x_min:.3f}, {config.wall_x_max:.3f}]"
        )
    if region.z_min < config.vertical_reach_min or region.z_max > config.vertical_reach_max:
        raise ValueError(
            f"region exceeds trained vertical reach "
            f"[{config.vertical_reach_min:.3f}, {config.vertical_reach_max:.3f}]"
        )

    stations = []
    all_strokes: List[Dict[str, object]] = []
    for station_index, (global_y_min, global_y_max) in enumerate(
        _partition_axis(region.y_min, region.y_max, config.max_station_width)
    ):
        base_y = (global_y_min + global_y_max) / 2.0
        local_y_min = global_y_min - base_y
        local_y_max = global_y_max - base_y
        selected_mode, strokes, direct_chain_limit_pass = _station_strokes(
            station_index=station_index,
            base_y=base_y,
            local_y_min=local_y_min,
            local_y_max=local_y_max,
            z_min=region.z_min,
            z_max=region.z_max,
            wall_x=region.wall_x,
            config=config,
            mode=mode,
        )
        stations.append(
            {
                "station_id": f"station-{station_index:02d}",
                "base_y_m": base_y,
                "global_region_yz": [global_y_min, global_y_max, region.z_min, region.z_max],
                "local_region_yz": [local_y_min, local_y_max, region.z_min, region.z_max],
                "selected_mode": selected_mode,
                "requires_reposition_from_previous": station_index > 0,
                "direct_chain_limit_pass": direct_chain_limit_pass,
                "requires_stabilization_controller": not direct_chain_limit_pass,
                "strokes": strokes,
            }
        )
        all_strokes.extend(strokes)

    requires_reposition = len(stations) > 1
    requires_stabilization = any(
        station["requires_stabilization_controller"] for station in stations
    )
    coverage = _measure_coverage(region, all_strokes, config)
    return {
        "schema_version": 1,
        "planner": "mixed_wall_brush_area_planner",
        "region": asdict(region),
        "config": asdict(config),
        "requested_mode": mode,
        "task_id": MIXED_TASK_ID,
        "checkpoint": MIXED_CHECKPOINT,
        "station_count": len(stations),
        "stroke_count": len(all_strokes),
        "requires_reposition_controller": requires_reposition,
        "requires_stabilization_controller": requires_stabilization,
        "continuous_execution_ready": not requires_reposition and not requires_stabilization,
        "blocked_reason": (
            "multi-station plan requires a validated stand-and-reposition controller"
            if requires_reposition
            else (
                "stroke sequence exceeds empirically validated direct-chain limits"
                if requires_stabilization
                else None
            )
        ),
        "stations": stations,
        "coverage": coverage,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--region-id", default="wall-region")
    parser.add_argument("--wall-x", type=float, required=True)
    parser.add_argument("--y-min", type=float, required=True)
    parser.add_argument("--y-max", type=float, required=True)
    parser.add_argument("--z-min", type=float, required=True)
    parser.add_argument("--z-max", type=float, required=True)
    parser.add_argument("--brush-width", type=float, default=0.05)
    parser.add_argument("--overlap", type=float, default=0.20)
    parser.add_argument("--mode", choices=("auto", "horizontal", "vertical", "crosshatch"), default="auto")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    plan = build_area_plan(
        WallRegion(args.region_id, args.wall_x, args.y_min, args.y_max, args.z_min, args.z_max),
        PlannerConfig(brush_width=args.brush_width, overlap=args.overlap),
        mode=args.mode,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(plan, indent=2))
    print(f"[INFO] Wrote {args.output}")


if __name__ == "__main__":
    main()
