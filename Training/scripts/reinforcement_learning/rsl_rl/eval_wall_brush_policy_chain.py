#!/usr/bin/env python3
"""Diagnose two validated wall-brush experts chained without a physical reset."""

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
    build_continuous_execution_audit,
    build_continuous_video_spec,
    resolve_body_index,
)

from isaaclab.app import AppLauncher

import cli_args  # isort: skip


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--task", required=True)
parser.add_argument("--checkpoint_a", required=True)
parser.add_argument("--checkpoint_b", required=True)
parser.add_argument("--prior_file_a", required=True)
parser.add_argument("--prior_file_b", required=True)
parser.add_argument("--prior_id_a", required=True, type=int)
parser.add_argument("--prior_id_b", required=True, type=int)
parser.add_argument("--axis_a", required=True, choices=("horizontal", "vertical"))
parser.add_argument("--axis_b", required=True, choices=("horizontal", "vertical"))
parser.add_argument("--combined_prior", required=True)
parser.add_argument("--steps_per_stroke", type=int, default=499)
parser.add_argument("--output", required=True)
parser.add_argument("--video", action="store_true", help="Record both strokes in one uninterrupted clip.")
parser.add_argument("--video_folder", default="/tmp/wall_brush_no_reset_video")
parser.add_argument("--video_name", default="wall_brush_two_expert_no_reset")
parser.add_argument("--camera_eye", default="-0.85,-1.65,1.22")
parser.add_argument("--camera_lookat", default="0.36,0.00,0.92")
parser.add_argument("--camera_resolution", default="1600,1000")
parser.add_argument("--brush_link", default="right_wrist_yaw_link")
parser.add_argument("--brush_tip_local_offset", default="0.1733,0.0075,0.0102")
parser.add_argument("--agent", default="rsl_rl_cfg_entry_point")
cli_args.add_rsl_rl_args(parser)
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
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


def _build_selected_prior_bundle(output: Path) -> None:
    """Package exactly the two selected validated priors; no mixed checkpoint is involved."""

    required = [
        "dreamcontrol_root_pos",
        "dreamcontrol_root_rot",
        "dreamcontrol_dof_pos",
        "dreamcontrol_true_wall_points",
        "constraint_frames",
        "dreamcontrol_brush_tip_ref",
    ]
    selected = []
    for path, prior_id in (
        (Path(args_cli.prior_file_a), args_cli.prior_id_a),
        (Path(args_cli.prior_file_b), args_cli.prior_id_b),
    ):
        with np.load(path, allow_pickle=False) as archive:
            missing = [key for key in required if key not in archive.files]
            if missing:
                raise KeyError(f"{path} is missing {missing}")
            selected.append({key: np.asarray(archive[key][prior_id : prior_id + 1]) for key in required})
            selected[-1]["fps"] = np.asarray(archive["fps"])
            selected[-1]["dreamcontrol_brush_offset"] = np.asarray(archive["dreamcontrol_brush_offset"])
    if not np.array_equal(selected[0]["fps"], selected[1]["fps"]):
        raise ValueError("selected priors use different fps")
    if not np.array_equal(selected[0]["dreamcontrol_brush_offset"], selected[1]["dreamcontrol_brush_offset"]):
        raise ValueError("selected priors use different brush offsets")
    bundle = {key: np.concatenate([selected[0][key], selected[1][key]], axis=0) for key in required}
    bundle["fps"] = selected[0]["fps"]
    bundle["dreamcontrol_brush_offset"] = selected[0]["dreamcontrol_brush_offset"]
    bundle["source_prior_ids"] = np.asarray([args_cli.prior_id_a, args_cli.prior_id_b], dtype=np.int64)
    bundle["source_axes"] = np.asarray([args_cli.axis_a, args_cli.axis_b])
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(output, **bundle)


def _build_runner(env, agent_cfg, checkpoint: str):
    if agent_cfg.class_name == "OnPolicyRunner":
        runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    elif agent_cfg.class_name == "DistillationRunner":
        runner = DistillationRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    else:
        raise ValueError(f"Unsupported runner class: {agent_cfg.class_name}")
    runner.load(checkpoint)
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


def _motion_state(raw):
    times = raw.episode_length_buf * raw.step_dt + raw.start_motion_times.to(raw.device)
    return raw.motion_lib.get_motion_state(raw.motion_ids, times)


def _reset_first_prior(raw) -> None:
    """The only physical reset in this diagnostic: initialize the first selected prior."""

    device = raw.device
    env_ids = torch.tensor([0], device=device)
    motion_ids = torch.tensor([0], device=device)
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


def _run_segment(env, policy, axis: str, source_prior_id: int, previous_action=None):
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
    progress_values = []
    next_anchor = 0
    max_foot_slip = 0.0
    min_root_z = float("inf")
    min_root_cos_z = float("inf")
    done = False
    first_action_jump = None
    last_action = previous_action
    for _ in range(args_cli.steps_per_stroke):
        with torch.inference_mode():
            actions = policy(obs)
            if first_action_jump is None and previous_action is not None:
                first_action_jump = float(torch.norm(actions - previous_action, dim=1)[0].item())
            obs, _, dones, _ = env.step(actions)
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
            contact_hits += int(contact_ok)
            row_hits += int(row_ok)
            combined_hits += int(contact_ok and row_ok)
            line = motion["wall_end"][0] - motion["wall_start"][0]
            phase = torch.sum((tip[0] - motion["wall_start"][0]) * line) / torch.sum(line * line).clamp_min(1.0e-6)
            progress_values.append(float(phase.clamp(0.0, 1.0).item()))
            if next_anchor < 3:
                anchor = motion["wall_points"][0, next_anchor, 1:3]
                if contact_ok and float(torch.norm(tip[0, 1:3] - anchor).item()) <= 0.05:
                    next_anchor += 1
            foot_xy = _as_torch(asset.data.body_state_w)[:, foot_ids, :2] - raw.scene.env_origins[:, None, :2]
            max_foot_slip = max(max_foot_slip, float(torch.norm(foot_xy - initial_foot_xy, dim=2).max().item()))
    denom = max(active_steps, 1)
    coverage = max(progress_values) - min(progress_values) if progress_values else 0.0
    contact_ratio = contact_hits / denom
    row_ratio = row_hits / denom
    combined_ratio = combined_hits / denom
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
        "ordered_anchor_hits": next_anchor,
        "row_coverage": coverage,
        "max_foot_slip_m": max_foot_slip,
        "min_root_z_m": min_root_z,
        "min_root_cos_z": min_root_cos_z,
        "first_action_jump_l2": first_action_jump,
        "segment_success": segment_success,
    }, last_action


@hydra_task_config(args_cli.task, args_cli.agent)
def main(env_cfg: ManagerBasedRLEnvCfg | DirectRLEnvCfg | DirectMARLEnvCfg, agent_cfg: RslRlBaseRunnerCfg):
    combined_prior = Path(args_cli.combined_prior)
    _build_selected_prior_bundle(combined_prior)
    agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, installed_version)
    env_cfg.scene.num_envs = 1
    env_cfg.seed = agent_cfg.seed
    env_cfg.sim.device = args_cli.device
    env_cfg.ref_motions_path = str(combined_prior)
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
    env_cfg.log_dir = os.path.dirname(args_cli.checkpoint_a)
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
            segment_count=2,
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
    runner_a, policy_a = _build_runner(env, agent_cfg, args_cli.checkpoint_a)
    runner_b, policy_b = _build_runner(env, agent_cfg, args_cli.checkpoint_b)
    initial_physical_reset_count = 0
    _reset_first_prior(env.unwrapped)
    initial_physical_reset_count += 1
    first, last_action = _run_segment(env, policy_a, args_cli.axis_a, args_cli.prior_id_a)
    transition = _switch_prior_without_reset(env.unwrapped, 1)
    second, _ = _run_segment(env, policy_b, args_cli.axis_b, args_cli.prior_id_b, last_action)
    direct_success = bool(
        first["segment_success"]
        and second["segment_success"]
        and transition["readiness"]["ready_for_direct_chain"]
    )
    payload = {
        "schema_version": 1,
        "diagnostic": "two_expert_no_physical_reset_chain",
        "combined_prior": str(combined_prior),
        "mixed_checkpoint_used": False,
        "steps_per_stroke": args_cli.steps_per_stroke,
        "segments": [first, second],
        "transition": transition,
        "direct_chain_success": direct_success,
        "requires_transition_controller": not direct_success,
        "recommended_transition": "direct" if direct_success else "stand_reposition",
    }
    env.close()
    video_files = []
    if video_spec is not None:
        video_folder = Path(str(video_spec["video_folder"]))
        video_files = sorted(
            str(path.resolve())
            for path in set(video_folder.glob(f"{video_spec['name_prefix']}*.mp4"))
            - existing_video_files
        )
    payload["continuous_execution_audit"] = build_continuous_execution_audit(
        segments=payload["segments"],
        transition=transition,
        initial_physical_reset_count=initial_physical_reset_count,
        video_files=video_files,
    )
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
    del runner_a, runner_b


if __name__ == "__main__":
    main()
    simulation_app.close()
