#!/usr/bin/env python3
"""Evaluate one wall-brush policy across a no-reset sequence of motion priors."""

from __future__ import annotations

import argparse
import json
import os
import sys
from math import acos, degrees
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from wall_brush_task_planner import (  # isort: skip
    assess_transition_readiness,
    build_continuous_video_spec,
    resolve_body_index,
)

from isaaclab.app import AppLauncher

import cli_args  # isort: skip


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--task", required=True)
parser.add_argument("--prior_file", required=True)
parser.add_argument("--prior_ids", required=True, help="Comma-separated sequence of prior IDs.")
parser.add_argument("--horizontal_count", required=True, type=int)
parser.add_argument("--steps_per_stroke", type=int, default=499)
parser.add_argument("--output", required=True)
parser.add_argument("--trajectory_output", help="Optional NPZ path for active-stroke fingertip/reference samples.")
parser.add_argument("--video", action="store_true", help="Record both strokes in one uninterrupted clip.")
parser.add_argument("--video_folder", default="/tmp/wall_brush_no_reset_video")
parser.add_argument("--video_name", default="mixed_wall_brush_sequence_no_reset")
parser.add_argument("--camera_eye", default="-0.85,-1.65,1.22")
parser.add_argument("--camera_lookat", default="0.36,0.00,0.92")
parser.add_argument("--camera_resolution", default="1600,1000")
parser.add_argument("--brush_link", default="right_wrist_yaw_link")
parser.add_argument("--brush_tip_local_offset", default="0.1733,0.0075,0.0102")
parser.add_argument("--agent", default="rsl_rl_cfg_entry_point")
cli_args.add_rsl_rl_args(parser)
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
if args_cli.video:
    args_cli.enable_cameras = True
sys.argv = [sys.argv[0]] + hydra_args

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import importlib.metadata as metadata

import gymnasium as gym
import numpy as np
import torch
from rsl_rl.runners import DistillationRunner, OnPolicyRunner

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation
from isaaclab.envs import DirectMARLEnv, DirectMARLEnvCfg, DirectRLEnvCfg, ManagerBasedRLEnvCfg, multi_agent_to_single_agent
from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg
import isaaclab.utils.math as math_utils
from isaaclab_rl.rsl_rl import RslRlBaseRunnerCfg, RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils.hydra import hydra_task_config
from isaaclab_tasks.utils.motion_lib.motion_lib_base import JointNamesOrder


installed_version = metadata.version("rsl-rl-lib")


def _as_torch(value):
    return value.torch if hasattr(value, "torch") else value


def _parse_triple(value: str):
    values = tuple(float(part.strip()) for part in value.split(","))
    if len(values) != 3:
        raise ValueError(f"expected three comma-separated floats, got {value!r}")
    return values


def _parse_resolution(value: str):
    values = tuple(int(part.strip()) for part in value.split(","))
    if len(values) != 2 or any(part <= 0 for part in values):
        raise ValueError(f"expected two positive comma-separated integers, got {value!r}")
    return values


def _build_runner(env, agent_cfg, checkpoint: str):
    if agent_cfg.class_name == "OnPolicyRunner":
        runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    elif agent_cfg.class_name == "DistillationRunner":
        runner = DistillationRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    else:
        raise ValueError(f"Unsupported runner class: {agent_cfg.class_name}")
    runner.load(
        checkpoint,
        load_cfg={
            "actor": True,
            "critic": True,
            "optimizer": False,
            "iteration": False,
            "rnd": True,
        },
    )
    return runner, runner.get_inference_policy(device=env.unwrapped.device)


def _policy_obs(env):
    result = env.get_observations()
    return result[0] if isinstance(result, tuple) else result


def _joint_ids(asset, device):
    return torch.tensor([asset.joint_names.index(name) for name in JointNamesOrder], device=device)


def _brush_tip(raw, asset, body_id):
    body_state = _as_torch(asset.data.body_state_w)
    link_pos = body_state[:, body_id, :3] - raw.scene.env_origins
    link_quat = math_utils.quat_unique(body_state[:, body_id, 3:7])
    offset = torch.tensor(_parse_triple(args_cli.brush_tip_local_offset), device=raw.device).reshape(1, 3)
    return link_pos + math_utils.quat_apply(link_quat, offset)


def _create_markers():
    wall = VisualizationMarkers(
        VisualizationMarkersCfg(
            prim_path="/Visuals/WallBrushSequence/wall",
            markers={
                "wall": sim_utils.SphereCfg(
                    radius=0.009,
                    visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.0, 0.55, 1.0)),
                )
            },
        )
    )
    plan = VisualizationMarkers(
        VisualizationMarkersCfg(
            prim_path="/Visuals/WallBrushSequence/plan",
            markers={
                "row": sim_utils.SphereCfg(
                    radius=0.010,
                    visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.85, 0.0)),
                ),
                "anchor": sim_utils.SphereCfg(
                    radius=0.022,
                    visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.0, 1.0)),
                ),
            },
        )
    )
    dynamic = VisualizationMarkers(
        VisualizationMarkersCfg(
            prim_path="/Visuals/WallBrushSequence/dynamic",
            markers={
                "tip": sim_utils.SphereCfg(
                    radius=0.025,
                    visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.0, 1.0, 0.0)),
                ),
                "reference": sim_utils.SphereCfg(
                    radius=0.018,
                    visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.3, 0.0)),
                ),
            },
        )
    )
    trail = VisualizationMarkers(
        VisualizationMarkersCfg(
            prim_path="/Visuals/WallBrushSequence/trail",
            markers={
                "trail": sim_utils.SphereCfg(
                    radius=0.009,
                    visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.0, 0.35, 1.0)),
                )
            },
        )
    )
    return wall, plan, dynamic, trail


def _show_static_patch(raw, markers) -> None:
    wall_marker, plan_marker, _, _ = markers
    origin = raw.scene.env_origins[0]
    motion_id = int(raw.motion_ids[0].item())
    points = raw.motion_lib.wall_points[motion_id : motion_id + 1] + origin.reshape(1, 1, 3)
    rows = []
    anchors = []
    blend = torch.linspace(0.0, 1.0, 31, device=raw.device).reshape(-1, 1)
    for motion_points in points:
        start = motion_points[0]
        end = motion_points[-1]
        row = start.reshape(1, 3) + blend * (end - start).reshape(1, 3)
        row[:, 0] -= 0.01
        rows.append(row)
        motion_anchors = motion_points.clone()
        motion_anchors[:, 0] -= 0.02
        anchors.append(motion_anchors)
    row_points = torch.cat(rows, dim=0)
    anchor_points = torch.cat(anchors, dim=0)
    plan_marker.visualize(
        translations=torch.cat((row_points, anchor_points), dim=0),
        marker_indices=torch.cat(
            (
                torch.zeros(len(row_points), device=raw.device, dtype=torch.long),
                torch.ones(len(anchor_points), device=raw.device, dtype=torch.long),
            )
        ),
    )

    wall_x = torch.mean(points[:, :, 0]) - 0.018
    y_values = torch.linspace(torch.min(points[:, :, 1]) - 0.10, torch.max(points[:, :, 1]) + 0.10, 13)
    z_values = torch.linspace(torch.min(points[:, :, 2]) - 0.08, torch.max(points[:, :, 2]) + 0.08, 13)
    wall_y, wall_z = torch.meshgrid(y_values.to(raw.device), z_values.to(raw.device), indexing="ij")
    wall_points = torch.stack(
        (torch.full_like(wall_y, wall_x), wall_y, wall_z), dim=-1
    ).reshape(-1, 3)
    wall_marker.visualize(translations=wall_points)


def _update_dynamic_markers(raw, markers, trail_points: list[torch.Tensor]) -> None:
    _, _, dynamic_marker, trail_marker = markers
    asset: Articulation = raw.scene["robot"]
    body_id = resolve_body_index(asset.body_names, args_cli.brush_link)
    origin = raw.scene.env_origins[0]
    tip = _brush_tip(raw, asset, body_id)[0] + origin
    motion = _motion_state(raw)
    reference = motion["brush_tip_pos"][0] + origin
    dynamic_marker.visualize(
        translations=torch.stack((tip, reference), dim=0),
        marker_indices=torch.tensor((0, 1), device=raw.device, dtype=torch.long),
    )
    if bool(motion["stroke_active"][0].item()):
        trail_points.append(tip.detach().clone())
    if trail_points:
        trail_marker.visualize(translations=torch.stack(trail_points, dim=0))


def _motion_state(raw):
    times = raw.episode_length_buf * raw.step_dt + raw.start_motion_times.to(raw.device)
    return raw.motion_lib.get_motion_state(raw.motion_ids, times)


def _reset_first_prior(raw, prior_id: int) -> None:
    """The only physical reset in this diagnostic: initialize the first selected prior."""

    device = raw.device
    env_ids = torch.tensor([0], device=device)
    motion_ids = torch.tensor([prior_id], device=device)
    raw.motion_ids[env_ids] = motion_ids
    raw.start_motion_times[env_ids] = 0.0
    raw.episode_length_buf[env_ids] = 0
    motion = raw.motion_lib.get_motion_state(motion_ids, torch.zeros(1, device=device))
    asset: Articulation = raw.scene["robot"]
    joint_ids = _joint_ids(asset, device)
    joint_pos = _as_torch(asset.data.default_joint_pos)[env_ids].clone()
    joint_vel = _as_torch(asset.data.default_joint_vel)[env_ids].clone()
    joint_pos[:, joint_ids] = motion["dof_pos"]
    asset.write_joint_state_to_sim(joint_pos, joint_vel, env_ids=env_ids)
    root_pose = torch.cat([motion["root_pos"] + raw.scene.env_origins[env_ids], motion["root_rot"]], dim=-1)
    asset.write_root_pose_to_sim(root_pose, env_ids=env_ids)
    asset.write_root_velocity_to_sim(torch.zeros((1, 6), device=device), env_ids=env_ids)
    raw.scene.write_data_to_sim()
    raw.sim.forward()
    raw.scene.update(raw.step_dt)


def _switch_prior_without_reset(raw, prior_id: int) -> dict:
    """Change only reference/time bookkeeping; never write root or joint state."""

    asset: Articulation = raw.scene["robot"]
    device = raw.device
    next_ids = torch.tensor([prior_id], device=device)
    next_motion = raw.motion_lib.get_motion_state(next_ids, torch.zeros(1, device=device))
    current_root_pos = _as_torch(asset.data.root_pos_w) - raw.scene.env_origins
    current_root_quat = math_utils.quat_unique(_as_torch(asset.data.root_quat_w))
    current_joint_all = _as_torch(asset.data.joint_pos).clone()
    current_joint = current_joint_all[:, _joint_ids(asset, device)]
    body_id = resolve_body_index(asset.body_names, args_cli.brush_link)
    current_tip = _brush_tip(raw, asset, body_id)
    root_matrix = math_utils.matrix_from_quat(current_root_quat)
    root_cos_z = float(root_matrix[0, 2, 2].clamp(-1.0, 1.0).item())
    metrics = {
        "root_height_m": float(current_root_pos[0, 2].item()),
        "torso_upright_deg": degrees(acos(root_cos_z)),
        "root_position_error_to_next_start_m": float(torch.norm(current_root_pos - next_motion["root_pos"], dim=1)[0].item()),
        "root_orientation_error_to_next_start_deg": float(
            torch.rad2deg(math_utils.quat_error_magnitude(next_motion["root_rot"], current_root_quat))[0].item()
        ),
        "mean_joint_error_to_next_start_rad": float(
            torch.mean(torch.abs(current_joint - next_motion["dof_pos"]), dim=1)[0].item()
        ),
        "brush_tip_error_to_next_start_m": float(torch.norm(current_tip - next_motion["brush_tip_pos"], dim=1)[0].item()),
    }
    raw.motion_ids[:] = prior_id
    raw.start_motion_times[:] = 0.0
    raw.episode_length_buf[:] = 0
    after_root_pos = (_as_torch(asset.data.root_pos_w) - raw.scene.env_origins).clone()
    after_root_quat = math_utils.quat_unique(_as_torch(asset.data.root_quat_w)).clone()
    after_joint_all = _as_torch(asset.data.joint_pos).clone()
    state_delta = {
        "root_position_max_abs_m": float(torch.max(torch.abs(after_root_pos - current_root_pos)).item()),
        "root_quaternion_max_abs": float(torch.max(torch.abs(after_root_quat - current_root_quat)).item()),
        "joint_position_max_abs_rad": float(torch.max(torch.abs(after_joint_all - current_joint_all)).item()),
    }
    physical_state_preserved = all(value <= 1.0e-9 for value in state_delta.values())
    return {
        "physical_state_preserved": physical_state_preserved,
        "reference_clock_reset": True,
        "reference_only_fields_changed": ["motion_ids", "start_motion_times", "episode_length_buf"],
        "state_delta": state_delta,
        "metrics": metrics,
        "readiness": assess_transition_readiness(metrics),
    }


def _run_segment(
    env,
    policy,
    axis: str,
    source_prior_id: int,
    previous_action=None,
    markers=None,
    trail_points=None,
):
    raw = env.unwrapped
    asset: Articulation = raw.scene["robot"]
    body_id = resolve_body_index(asset.body_names, args_cli.brush_link)
    foot_ids = torch.tensor(
        [asset.body_names.index(name) for name in ("left_ankle_roll_link", "right_ankle_roll_link")],
        device=raw.device,
    )
    initial_foot_xy = (_as_torch(asset.data.body_state_w)[:, foot_ids, :2] - raw.scene.env_origins[:, None, :2]).clone()
    obs = _policy_obs(env)
    active_steps = 0
    contact_hits = 0
    row_hits = 0
    combined_hits = 0
    strict_row_hits = 0
    strict_combined_hits = 0
    progress_values = []
    next_anchor = 0
    next_strict_anchor = 0
    max_foot_slip = 0.0
    min_root_z = float("inf")
    min_root_cos_z = float("inf")
    done = False
    first_action_jump = None
    last_action = previous_action
    trajectory = {
        "control_step": [],
        "actual_tip": [],
        "reference_tip": [],
        "wall_start": [],
        "wall_mid": [],
        "wall_end": [],
    }
    for control_step in range(args_cli.steps_per_stroke):
        with torch.inference_mode():
            actions = policy(obs)
            if first_action_jump is None and previous_action is not None:
                first_action_jump = float(torch.norm(actions - previous_action, dim=1)[0].item())
            obs, _, dones, _ = env.step(actions)
        if markers is not None:
            _update_dynamic_markers(raw, markers, trail_points)
        last_action = actions.detach().clone()
        root_quat = math_utils.quat_unique(_as_torch(asset.data.root_quat_w))
        root_rot = math_utils.matrix_from_quat(root_quat)
        root_pos = _as_torch(asset.data.root_pos_w) - raw.scene.env_origins
        min_root_z = min(min_root_z, float(root_pos[0, 2].item()))
        min_root_cos_z = min(min_root_cos_z, float(root_rot[0, 2, 2].item()))
        if bool(dones[0].item()):
            done = True
            break
        motion = _motion_state(raw)
        if bool(motion["stroke_active"][0].item()):
            active_steps += 1
            tip = _brush_tip(raw, asset, body_id)
            wall_error = float(torch.abs(tip[0, 0] - motion["wall_mid"][0, 0]).item())
            row_error = float(torch.norm(tip[0, 1:3] - motion["brush_tip_pos"][0, 1:3]).item())
            contact_ok = wall_error <= 0.03
            row_ok = row_error <= 0.05
            strict_row_ok = row_error <= 0.03
            contact_hits += int(contact_ok)
            row_hits += int(row_ok)
            combined_hits += int(contact_ok and row_ok)
            strict_row_hits += int(strict_row_ok)
            strict_combined_hits += int(contact_ok and strict_row_ok)
            line = motion["wall_end"][0] - motion["wall_start"][0]
            phase = torch.sum((tip[0] - motion["wall_start"][0]) * line) / torch.sum(line * line).clamp_min(1.0e-6)
            progress_values.append(float(phase.clamp(0.0, 1.0).item()))
            trajectory["control_step"].append(control_step + 1)
            trajectory["actual_tip"].append(tip[0].detach().cpu().numpy())
            trajectory["reference_tip"].append(motion["brush_tip_pos"][0].detach().cpu().numpy())
            trajectory["wall_start"].append(motion["wall_start"][0].detach().cpu().numpy())
            trajectory["wall_mid"].append(motion["wall_mid"][0].detach().cpu().numpy())
            trajectory["wall_end"].append(motion["wall_end"][0].detach().cpu().numpy())
            if next_anchor < 3:
                anchor = motion["wall_points"][0, next_anchor, 1:3]
                if contact_ok and float(torch.norm(tip[0, 1:3] - anchor).item()) <= 0.05:
                    next_anchor += 1
            if next_strict_anchor < 3:
                strict_anchor = motion["wall_points"][0, next_strict_anchor, 1:3]
                if contact_ok and float(torch.norm(tip[0, 1:3] - strict_anchor).item()) <= 0.03:
                    next_strict_anchor += 1
            foot_xy = _as_torch(asset.data.body_state_w)[:, foot_ids, :2] - raw.scene.env_origins[:, None, :2]
            max_foot_slip = max(max_foot_slip, float(torch.norm(foot_xy - initial_foot_xy, dim=2).max().item()))
    denom = max(active_steps, 1)
    coverage = max(progress_values) - min(progress_values) if progress_values else 0.0
    contact_ratio = contact_hits / denom
    row_ratio = row_hits / denom
    combined_ratio = combined_hits / denom
    strict_row_ratio = strict_row_hits / denom
    strict_combined_ratio = strict_combined_hits / denom
    segment_success = (
        not done
        and active_steps > 0
        and contact_ratio >= 0.60
        and row_ratio >= 0.60
        and combined_ratio >= 0.50
        and coverage >= 0.70
        and next_anchor >= 3
        and max_foot_slip <= 0.05
        and min_root_z >= 0.65
        and min_root_cos_z >= 0.90
    )
    strict_segment_success = (
        not done
        and active_steps > 0
        and contact_ratio >= 0.60
        and strict_row_ratio >= 0.60
        and strict_combined_ratio >= 0.50
        and coverage >= 0.85
        and next_strict_anchor >= 3
        and max_foot_slip <= 0.05
        and min_root_z >= 0.65
        and min_root_cos_z >= 0.90
    )
    return {
        "axis": axis,
        "source_prior_id": source_prior_id,
        "combined_prior_id": int(raw.motion_ids[0].item()),
        "steps_requested": args_cli.steps_per_stroke,
        "ended_early": done,
        "active_steps": active_steps,
        "contact_ratio": contact_ratio,
        "row_ratio": row_ratio,
        "combined_ratio": combined_ratio,
        "strict_row_ratio_3cm": strict_row_ratio,
        "strict_combined_ratio_3cm": strict_combined_ratio,
        "ordered_anchor_hits": next_anchor,
        "strict_ordered_anchor_hits_3cm": next_strict_anchor,
        "row_coverage": coverage,
        "max_foot_slip_m": max_foot_slip,
        "min_root_z_m": min_root_z,
        "min_root_cos_z": min_root_cos_z,
        "first_action_jump_l2": first_action_jump,
        "segment_success": segment_success,
        "strict_segment_success": strict_segment_success,
    }, last_action, trajectory


@hydra_task_config(args_cli.task, args_cli.agent)
def main(env_cfg: ManagerBasedRLEnvCfg | DirectRLEnvCfg | DirectMARLEnvCfg, agent_cfg: RslRlBaseRunnerCfg):
    if not args_cli.checkpoint:
        raise ValueError("--checkpoint is required")
    prior_ids = [int(value.strip()) for value in args_cli.prior_ids.split(",") if value.strip()]
    if len(prior_ids) < 2:
        raise ValueError("--prior_ids must contain at least two motion IDs")
    with np.load(args_cli.prior_file, allow_pickle=False) as archive:
        total_motions = int(archive["dreamcontrol_dof_pos"].shape[0])
    invalid = [prior_id for prior_id in prior_ids if not 0 <= prior_id < total_motions]
    if invalid:
        raise ValueError(f"prior IDs outside [0, {total_motions - 1}]: {invalid}")
    if not 0 <= args_cli.horizontal_count <= total_motions:
        raise ValueError("--horizontal_count must be in [0, prior motion count]")

    agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, installed_version)
    env_cfg.scene.num_envs = 1
    env_cfg.seed = agent_cfg.seed
    env_cfg.sim.device = args_cli.device
    env_cfg.ref_motions_path = args_cli.prior_file
    env_cfg.episode_length_s = args_cli.steps_per_stroke / 50.0 + 0.02
    if hasattr(env_cfg, "wall_brush_expected_motion_count"):
        env_cfg.wall_brush_expected_motion_count = total_motions
    if hasattr(env_cfg, "wall_brush_horizontal_motion_count"):
        env_cfg.wall_brush_horizontal_motion_count = args_cli.horizontal_count
    env_cfg.viewer.eye = _parse_triple(args_cli.camera_eye)
    env_cfg.viewer.lookat = _parse_triple(args_cli.camera_lookat)
    env_cfg.viewer.resolution = _parse_resolution(args_cli.camera_resolution)
    env_cfg.viewer.origin_type = "world"
    if hasattr(env_cfg.scene, "wall"):
        env_cfg.scene.wall.spawn.visual_material = sim_utils.PreviewSurfaceCfg(
            diffuse_color=(0.10, 0.50, 1.00),
            metallic=0.0,
            opacity=0.85,
        )
    if hasattr(env_cfg.observations, "policy") and hasattr(env_cfg.observations.policy, "enable_corruption"):
        env_cfg.observations.policy.enable_corruption = False
    env_cfg.log_dir = os.path.dirname(args_cli.checkpoint)
    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)
    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)
    video_spec = None
    existing_video_files = set()
    if args_cli.video:
        video_spec = build_continuous_video_spec(
            video_folder=args_cli.video_folder,
            video_name=args_cli.video_name,
            steps_per_segment=args_cli.steps_per_stroke,
            segment_count=len(prior_ids),
        )
        video_folder = Path(str(video_spec["video_folder"]))
        video_folder.mkdir(parents=True, exist_ok=True)
        existing_video_files = set(video_folder.glob(f"{video_spec['name_prefix']}*.mp4"))
        env = gym.wrappers.RecordVideo(
            env,
            video_folder=str(video_folder),
            name_prefix=str(video_spec["name_prefix"]),
            step_trigger=lambda step: step == int(video_spec["step_trigger_step"]),
            video_length=int(video_spec["video_length"]),
            disable_logger=True,
        )
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    runner, policy = _build_runner(env, agent_cfg, args_cli.checkpoint)
    markers = _create_markers() if args_cli.video else None
    trail_points = []
    initial_physical_reset_count = 0
    _reset_first_prior(env.unwrapped, prior_ids[0])
    initial_physical_reset_count += 1
    if markers is not None:
        _show_static_patch(env.unwrapped, markers)
        _update_dynamic_markers(env.unwrapped, markers, trail_points)
    segments = []
    transitions = []
    trajectory_segments = []
    last_action = None
    for sequence_index, prior_id in enumerate(prior_ids):
        if sequence_index:
            transition = _switch_prior_without_reset(env.unwrapped, prior_id)
            transition["from_prior_id"] = prior_ids[sequence_index - 1]
            transition["to_prior_id"] = prior_id
            transitions.append(transition)
        axis = "horizontal" if prior_id < args_cli.horizontal_count else "vertical"
        segment, last_action, trajectory = _run_segment(
            env,
            policy,
            axis,
            prior_id,
            last_action,
            markers=markers,
            trail_points=trail_points,
        )
        segment["sequence_index"] = sequence_index
        segments.append(segment)
        trajectory_segments.append(trajectory)

    all_segments_success = all(segment["segment_success"] for segment in segments)
    all_strict_segments_success = all(segment["strict_segment_success"] for segment in segments)
    all_handoffs_preserved_state = all(
        transition["physical_state_preserved"] for transition in transitions
    )
    direct_success = all_segments_success and all_handoffs_preserved_state
    payload = {
        "schema_version": 1,
        "diagnostic": "mixed_policy_multi_stroke_no_physical_reset_sequence",
        "checkpoint": args_cli.checkpoint,
        "prior_file": args_cli.prior_file,
        "prior_ids": prior_ids,
        "horizontal_count": args_cli.horizontal_count,
        "mixed_checkpoint_used": True,
        "steps_per_stroke": args_cli.steps_per_stroke,
        "segments": segments,
        "transitions": transitions,
        "direct_chain_success": direct_success,
        "strict_direct_chain_success": all_strict_segments_success and all_handoffs_preserved_state,
        "requires_transition_controller": not direct_success,
        "recommended_transition": "direct" if direct_success else "stand_reposition",
    }
    env.close()
    if args_cli.trajectory_output:
        segment_index = []
        axis_command = []
        prior_id_samples = []
        control_step = []
        actual_tip = []
        reference_tip = []
        wall_start = []
        wall_mid = []
        wall_end = []
        for index, (prior_id, trajectory) in enumerate(zip(prior_ids, trajectory_segments)):
            sample_count = len(trajectory["control_step"])
            segment_index.extend([index] * sample_count)
            axis_command.extend([0 if prior_id < args_cli.horizontal_count else 1] * sample_count)
            prior_id_samples.extend([prior_id] * sample_count)
            control_step.extend(trajectory["control_step"])
            actual_tip.extend(trajectory["actual_tip"])
            reference_tip.extend(trajectory["reference_tip"])
            wall_start.extend(trajectory["wall_start"])
            wall_mid.extend(trajectory["wall_mid"])
            wall_end.extend(trajectory["wall_end"])
        trajectory_output = Path(args_cli.trajectory_output)
        trajectory_output.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            trajectory_output,
            segment_index=np.asarray(segment_index, dtype=np.int64),
            axis_command=np.asarray(axis_command, dtype=np.int64),
            prior_id=np.asarray(prior_id_samples, dtype=np.int64),
            control_step=np.asarray(control_step, dtype=np.int64),
            actual_tip=np.asarray(actual_tip, dtype=np.float32),
            reference_tip=np.asarray(reference_tip, dtype=np.float32),
            wall_start=np.asarray(wall_start, dtype=np.float32),
            wall_mid=np.asarray(wall_mid, dtype=np.float32),
            wall_end=np.asarray(wall_end, dtype=np.float32),
            control_fps=np.asarray(50.0, dtype=np.float32),
        )
        payload["trajectory_output"] = str(trajectory_output.resolve())
        print(f"[INFO] Wrote {trajectory_output}")
    video_files = []
    if video_spec is not None:
        video_folder = Path(str(video_spec["video_folder"]))
        video_files = sorted(
            str(path.resolve())
            for path in set(video_folder.glob(f"{video_spec['name_prefix']}*.mp4"))
            - existing_video_files
        )
    handoff_physical_reset_count = 0 if all_handoffs_preserved_state else 1
    payload["continuous_execution_audit"] = {
        "initial_physical_reset_count": initial_physical_reset_count,
        "handoff_physical_reset_count": handoff_physical_reset_count,
        "total_physical_reset_count": initial_physical_reset_count + handoff_physical_reset_count,
        "reference_clock_reset_count": len(transitions),
        "physical_state_preserved_at_every_handoff": all_handoffs_preserved_state,
        "segment_success_count": sum(segment["segment_success"] for segment in segments),
        "strict_segment_success_count": sum(segment["strict_segment_success"] for segment in segments),
        "segment_count": len(segments),
        "continuous_no_reset_between_strokes": direct_success,
        "video_files": video_files,
        "single_continuous_video": len(video_files) == 1,
        "acceptance_pass": direct_success and len(video_files) == 1,
    }
    payload["video"] = {
        "requested": bool(args_cli.video),
        "spec": video_spec,
        "files": video_files,
    }
    output = Path(args_cli.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))
    print(f"[INFO] Wrote {output}")
    del runner


if __name__ == "__main__":
    main()
    simulation_app.close()
