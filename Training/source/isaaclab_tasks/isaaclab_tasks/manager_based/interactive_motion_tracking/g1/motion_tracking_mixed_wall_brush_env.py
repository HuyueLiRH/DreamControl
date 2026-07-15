# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

import torch

import isaaclab_tasks.manager_based.locomotion.velocity.mdp as mdp
import isaaclab.utils.math as math_utils
from isaaclab.assets import Articulation
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

from isaaclab_tasks.manager_based.interactive_motion_tracking.g1.motion_tracking_wall_brush_env import (
    G1WallBrushDreamControlKimodoFingertipVelocityMatchedAntiJitterRewards,
    G1WallBrushNoWallCollisionDreamControlKimodoFingertipVelocityMatchedAntiJitterEnvCfg,
    WallBrushDreamControlEventCfg,
)
from isaaclab_tasks.utils.motion_lib.motion_lib_base import JointNamesOrder


MIXED_WALL_BRUSH_PRIOR = (
    "../TrajGen/sample/Wall_Brush_Mixed_102H_108V_20260708/"
    "wall_brush_mixed_102h_108v_prior_references_dreamcontrol_staged250_visual_source_v1.npz"
)


def _cfg_bool(env, name: str, default: bool) -> bool:
    if not hasattr(env, name):
        setattr(env, name, bool(getattr(env.cfg, name, default)))
    return bool(getattr(env, name))


def _cfg_float(env, name: str, default: float) -> float:
    if not hasattr(env, name):
        setattr(env, name, float(getattr(env.cfg, name, default)))
    return float(getattr(env, name))


def _uniform_abs(shape: tuple[int, ...], limit: float, device: str | torch.device) -> torch.Tensor:
    if limit <= 0.0:
        return torch.zeros(shape, device=device)
    return torch.empty(shape, device=device).uniform_(-limit, limit)


def _resolved_joint_ids(asset: Articulation, asset_cfg: SceneEntityCfg, device: str | torch.device) -> torch.Tensor:
    joint_ids = asset_cfg.joint_ids
    if isinstance(joint_ids, slice):
        return torch.arange(asset.data.joint_pos.shape[1], device=device, dtype=torch.long)
    return torch.as_tensor(joint_ids, device=device, dtype=torch.long)


def _sample_mixed_wall_brush_start_times(env, motion_ids: torch.Tensor) -> torch.Tensor:
    if not hasattr(env, "random_phase_reset_enabled"):
        env.random_phase_reset_enabled = bool(getattr(env.cfg, "random_phase_reset_enabled", True))
    if not env.random_phase_reset_enabled:
        return torch.zeros(len(motion_ids), device=env.device)
    if not hasattr(env, "random_phase_min_remaining_s"):
        env.random_phase_min_remaining_s = float(getattr(env.cfg, "random_phase_min_remaining_s", 2.0))
    min_remaining_s = env.random_phase_min_remaining_s
    motion_lengths = env.motion_lib.get_motion_length(motion_ids)
    max_start = torch.clamp(motion_lengths - min_remaining_s, min=0.0)
    return torch.rand(len(motion_ids), device=env.device) * max_start


def reset_joints_for_mixed_wall_brush_random_phase(
    env,
    env_ids: torch.Tensor,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", joint_names=JointNamesOrder, preserve_order=True),
):
    """Reset joints to a sampled mixed-prior phase and add small train-time state noise."""

    asset: Articulation = env.scene[asset_cfg.name]
    joint_pos = asset.data.default_joint_pos[env_ids].clone()
    joint_vel = asset.data.default_joint_vel[env_ids].clone()
    if hasattr(env, "motion_lib") and hasattr(env, "motion_ids") and hasattr(env, "start_motion_times"):
        env.motion_ids[env_ids] = torch.randint(0, int(env.total_motions), (len(env_ids),), device=env.device)
        motion_ids = env.motion_ids.clone().detach().to(device=env.device, dtype=torch.long)[env_ids]
        env.start_motion_times[env_ids] = _sample_mixed_wall_brush_start_times(env, motion_ids)
        motion_times = env.start_motion_times.clone().detach().to(device=env.device, dtype=torch.float32)[env_ids]
        motion_res = env.motion_lib.get_motion_state(motion_ids, motion_times)
        joint_ids = _resolved_joint_ids(asset, asset_cfg, env.device)
        joint_pos[:, joint_ids] = motion_res["dof_pos"]

    joint_noise = _cfg_float(env, "reset_joint_position_noise_range", 0.015)
    joint_vel_noise = _cfg_float(env, "reset_joint_velocity_noise_range", 0.05)
    joint_ids = _resolved_joint_ids(asset, asset_cfg, env.device)
    joint_pos[:, joint_ids] += _uniform_abs((len(env_ids), len(joint_ids)), joint_noise, env.device)
    joint_vel[:, joint_ids] += _uniform_abs((len(env_ids), len(joint_ids)), joint_vel_noise, env.device)
    asset.write_joint_state_to_sim(joint_pos, joint_vel, env_ids=env_ids)


def reset_root_state_for_mixed_wall_brush_random_phase(
    env,
    env_ids: torch.Tensor,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    offset_z: float = 0.0,
):
    """Reset root to the same sampled prior phase used by the joint reset."""

    asset: Articulation = env.scene[asset_cfg.name]
    if hasattr(env, "motion_lib") and hasattr(env, "motion_ids") and hasattr(env, "start_motion_times"):
        motion_times = env.start_motion_times.clone().detach().to(device=env.device, dtype=torch.float32)[env_ids]
        motion_ids = env.motion_ids.clone().detach().to(device=env.device, dtype=torch.long)[env_ids]
        motion_res = env.motion_lib.get_motion_state(motion_ids, motion_times)
        positions = motion_res["root_pos"] + env.scene.env_origins[env_ids]
        orientations = motion_res["root_rot"].clone()
    else:
        root_state = asset.data.default_root_state[env_ids].clone()
        positions = root_state[:, :3] + env.scene.env_origins[env_ids]
        orientations = root_state[:, 3:7]

    positions[:, 2] += offset_z
    root_xy_noise = _cfg_float(env, "reset_root_xy_noise_range", 0.015)
    root_z_noise = _cfg_float(env, "reset_root_z_noise_range", 0.005)
    root_yaw_noise = _cfg_float(env, "reset_root_yaw_noise_range", 0.02)
    positions[:, :2] += _uniform_abs((len(env_ids), 2), root_xy_noise, env.device)
    positions[:, 2] += _uniform_abs((len(env_ids),), root_z_noise, env.device)
    if root_yaw_noise > 0.0:
        zeros = torch.zeros(len(env_ids), device=env.device)
        yaw = _uniform_abs((len(env_ids),), root_yaw_noise, env.device)
        orientations = math_utils.quat_mul(math_utils.quat_from_euler_xyz(zeros, zeros, yaw), orientations)

    velocities = torch.zeros((len(env_ids), 6), device=env.device)
    root_velocity_noise = _cfg_float(env, "reset_root_velocity_noise_range", 0.05)
    velocities += _uniform_abs((len(env_ids), 6), root_velocity_noise, env.device)
    asset.write_root_pose_to_sim(torch.cat([positions, orientations], dim=-1), env_ids=env_ids)
    asset.write_root_velocity_to_sim(velocities, env_ids=env_ids)


@configclass
class G1MixedWallBrushDreamControlKimodoFingertipVelocityMatchedAntiJitterRewards(
    G1WallBrushDreamControlKimodoFingertipVelocityMatchedAntiJitterRewards
):
    """Velocity-matched KIMODO fingertip rewards for mixed horizontal and vertical wall-brushing."""


@configclass
class MixedWallBrushRandomizedEventCfg(WallBrushDreamControlEventCfg):
    """Reset and train-time perturbations for mixed horizontal/vertical wall-brushing."""

    physics_material = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "static_friction_range": (0.85, 1.15),
            "dynamic_friction_range": (0.75, 1.05),
            "restitution_range": (0.0, 0.0),
            "num_buckets": 64,
        },
    )
    add_body_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "mass_distribution_params": (0.98, 1.02),
            "operation": "scale",
            "recompute_inertia": True,
        },
    )
    base_external_force_torque = EventTerm(
        func=mdp.apply_external_force_torque,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="torso_link"),
            "force_range": (-8.0, 8.0),
            "torque_range": (-2.0, 2.0),
        },
    )
    reset_robot_joints = EventTerm(
        func=reset_joints_for_mixed_wall_brush_random_phase,
        mode="reset",
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=JointNamesOrder, preserve_order=True)},
    )
    reset_base = EventTerm(
        func=reset_root_state_for_mixed_wall_brush_random_phase,
        mode="reset",
        params={"offset_z": 0.0},
    )
    push_robot = EventTerm(
        func=mdp.push_by_setting_velocity,
        mode="interval",
        interval_range_s=(2.5, 4.5),
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "velocity_range": {
                "x": (-0.08, 0.08),
                "y": (-0.08, 0.08),
                "yaw": (-0.12, 0.12),
            },
        },
    )


@configclass
class G1MixedWallBrushNoWallCollisionDreamControlKimodoFingertipVelocityMatchedAntiJitterEnvCfg(
    G1WallBrushNoWallCollisionDreamControlKimodoFingertipVelocityMatchedAntiJitterEnvCfg
):
    """Full-body mixed wall-brush task using accepted horizontal and vertical staged250 priors."""

    rewards: G1MixedWallBrushDreamControlKimodoFingertipVelocityMatchedAntiJitterRewards = (
        G1MixedWallBrushDreamControlKimodoFingertipVelocityMatchedAntiJitterRewards()
    )
    events: MixedWallBrushRandomizedEventCfg = MixedWallBrushRandomizedEventCfg()

    def __post_init__(self):
        super().__post_init__()
        self.ref_motions_path = MIXED_WALL_BRUSH_PRIOR
        self.wall_brush_stroke_axis = "mixed"
        self.wall_brush_expected_motion_count = 210
        self.random_phase_reset_enabled = True
        self.random_phase_min_remaining_s = 2.0
        self.reset_joint_position_noise_range = 0.015
        self.reset_joint_velocity_noise_range = 0.05
        self.reset_root_xy_noise_range = 0.015
        self.reset_root_z_noise_range = 0.005
        self.reset_root_yaw_noise_range = 0.02
        self.reset_root_velocity_noise_range = 0.05
        self.sim.physx.enable_external_forces_every_iteration = True
