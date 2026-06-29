#!/usr/bin/env python3
"""prepare_kimodo_g1skel34_clean_usd: make the KIMODO G1 USD IsaacLab-loadable.

The KIMODO g1skel34 USD exported from MJCF currently contains two articulation
roots: the real pelvis articulation and an extra worldBody articulation. IsaacLab
expects a single articulation below the robot prim, so this script writes a
separate clean USD with the worldBody articulation APIs removed.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from isaaclab.app import AppLauncher


DEFAULT_SOURCE_USD = (
    "HumanoidVerse/humanoidverse/data/robots/g1/"
    "g1_kimodo_g1skel34_robot_only_collision_attached.usd"
)
DEFAULT_OUTPUT_USD = (
    "HumanoidVerse/humanoidverse/data/robots/g1/"
    "g1_kimodo_g1skel34_robot_only_collision_attached_single_articulation.usd"
)
EXPECTED_ROOT = "/g1_kimodo_g1skel34_robot_only/pelvis/pelvis"
EXTRA_ROOT = "/g1_kimodo_g1skel34_robot_only/worldBody"


parser = argparse.ArgumentParser(description="prepare_kimodo_g1skel34_clean_usd")
parser.add_argument("--input", type=Path, default=Path(DEFAULT_SOURCE_USD), help="Source KIMODO g1skel34 USD.")
parser.add_argument("--output", type=Path, default=Path(DEFAULT_OUTPUT_USD), help="Clean USD output path.")
parser.add_argument("--report", type=Path, default=None, help="Optional JSON report path.")
parser.add_argument("--expected_root", type=str, default=EXPECTED_ROOT)
parser.add_argument("--extra_root", type=str, default=EXTRA_ROOT)
parser.add_argument("--force", action="store_true", help="Overwrite output when it already exists.")
parser.add_argument("--strict", action="store_true", help="Exit non-zero if validation fails.")
AppLauncher.add_app_launcher_args(parser)
args_cli, _ = parser.parse_known_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

from pxr import PhysxSchema, Usd, UsdPhysics  # noqa: E402


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return value


def _articulation_roots(stage: Usd.Stage) -> list[dict[str, Any]]:
    roots: list[dict[str, Any]] = []
    for prim in stage.Traverse():
        if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
            roots.append({"path": str(prim.GetPath()), "apis": list(prim.GetAppliedSchemas())})
    return roots


def _remove_extra_articulation(stage: Usd.Stage, extra_root: str) -> list[str]:
    removed: list[str] = []
    prim = stage.GetPrimAtPath(extra_root)
    if not prim.IsValid():
        return removed
    if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
        prim.RemoveAPI(UsdPhysics.ArticulationRootAPI)
        removed.append("UsdPhysics.ArticulationRootAPI")
    if prim.HasAPI(PhysxSchema.PhysxArticulationAPI):
        prim.RemoveAPI(PhysxSchema.PhysxArticulationAPI)
        removed.append("PhysxSchema.PhysxArticulationAPI")
    return removed


def _write_report(report: dict[str, Any]) -> None:
    if args_cli.report is not None:
        args_cli.report.parent.mkdir(parents=True, exist_ok=True)
        args_cli.report.write_text(json.dumps(_json_safe(report), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(_json_safe(report), indent=2, sort_keys=True), flush=True)


def main() -> None:
    input_path = args_cli.input.expanduser()
    output_path = args_cli.output.expanduser()
    if not input_path.exists():
        raise FileNotFoundError(input_path)
    if output_path.exists() and not args_cli.force:
        raise FileExistsError(f"{output_path} already exists; pass --force to overwrite")
    if input_path.resolve() == output_path.resolve():
        raise ValueError("input and output must be different paths")

    stage = Usd.Stage.Open(str(input_path))
    if stage is None:
        raise RuntimeError(f"Could not open USD stage: {input_path}")

    before_roots = _articulation_roots(stage)
    removed = _remove_extra_articulation(stage, args_cli.extra_root)
    after_roots = _articulation_roots(stage)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    stage.GetRootLayer().Export(str(args_cli.output))

    verify_stage = Usd.Stage.Open(str(output_path))
    if verify_stage is None:
        raise RuntimeError(f"Could not reopen clean USD: {output_path}")
    final_roots = _articulation_roots(verify_stage)
    final_root_paths = [root["path"] for root in final_roots]

    failures: list[str] = []
    if args_cli.expected_root not in final_root_paths:
        failures.append(f"expected articulation root missing: {args_cli.expected_root}")
    if args_cli.extra_root in final_root_paths:
        failures.append(f"extra articulation root still present: {args_cli.extra_root}")
    if len(final_roots) != 1:
        failures.append(f"expected exactly one articulation root, got {len(final_roots)}")

    report = {
        "script": "prepare_kimodo_g1skel34_clean_usd",
        "input": str(input_path),
        "output": str(output_path),
        "expected_root": args_cli.expected_root,
        "extra_root": args_cli.extra_root,
        "removed_apis": removed,
        "articulation_roots_before": before_roots,
        "articulation_roots_after_edit": after_roots,
        "articulation_roots": final_roots,
        "failures": failures,
        "passed": not failures,
    }
    _write_report(report)
    if args_cli.strict and failures:
        raise SystemExit(1)


try:
    main()
finally:
    simulation_app.close()
