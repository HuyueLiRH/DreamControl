# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

import os
from pathlib import Path

import torch
import torch.nn.functional as F

from isaaclab.assets import Articulation
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass
import isaaclab_tasks.manager_based.locomotion.velocity.mdp as mdp

from isaaclab_tasks.manager_based.interactive_motion_tracking.g1.motion_tracking_wall_brush_env import (
    KIMODO_BRUSH_LINK,
    KIMODO_BRUSH_TIP_LOCAL_OFFSET,
    LEFT_ARM_JOINTS_MASK,
    LOWER_BODY_JOINTS_MASK,
    RIGHT_ARM_JOINTS_MASK,
    WallBrushKimodoNoRetreatEventCfg,
    G1WallBrushDreamControlKimodoFingertipVelocityMatchedAntiJitterRewards,
    G1WallBrushNoWallCollisionDreamControlKimodoFingertipVelocityMatchedAntiJitterEnvCfg,
    ObservationsCfg,
    base_drift_penalty,
    foot_slip_from_reset_penalty,
    joint_deviation_ref_l1,
)
from isaaclab_tasks.utils.motion_lib.motion_lib_base import JointNamesOrder


MIXED_WALL_BRUSH_PRIOR = (
    "../TrajGen/sample/Wall_Brush_Mixed_102H_108V_20260708/"
    "wall_brush_mixed_102h_108v_prior_references_dreamcontrol_staged250_visual_source_v1.npz"
)
HORIZONTAL_MOTION_COUNT = 102
STABILITY_ANCHOR_CHECKPOINT = (
    "/project/huyue/src/DreamControl/Training/logs/rsl_rl/g1/"
    "mixed_clean_commanded_two_teacher_dagger_epsfixed_round1_20260710/model_0.pt"
)
STABILITY_ACTION_WEIGHTS = tuple(
    2.0 * lower + 1.5 * left + 0.35 * right
    for lower, left, right in zip(LOWER_BODY_JOINTS_MASK, LEFT_ARM_JOINTS_MASK, RIGHT_ARM_JOINTS_MASK)
)
STABILITY_ANCHOR_WEIGHTS = tuple(
    0.35 * lower + 0.50 * left + 1.0 * right
    for lower, left, right in zip(LOWER_BODY_JOINTS_MASK, LEFT_ARM_JOINTS_MASK, RIGHT_ARM_JOINTS_MASK)
)


def _torch_load(path: str | Path):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


class _FrozenCheckpointActor:
    """Small deterministic reader for the frozen mixed-policy action anchor."""

    def __init__(self, checkpoint: str | Path, device: torch.device):
        state = _torch_load(checkpoint).get("actor_state_dict", {})
        layer_indices = (0, 2, 4, 6)
        required = ["obs_normalizer._mean", "obs_normalizer._std"]
        required += [f"mlp.{index}.{suffix}" for index in layer_indices for suffix in ("weight", "bias")]
        missing = [key for key in required if key not in state]
        if missing:
            raise ValueError(f"stability anchor checkpoint is missing actor keys: {missing}")
        if state["mlp.0.weight"].shape[1] != 994 or state["mlp.6.weight"].shape[0] != len(
            STABILITY_ACTION_WEIGHTS
        ):
            raise ValueError("stability anchor checkpoint must use 994D observations and 27D actions")
        self.mean = state["obs_normalizer._mean"].to(device).reshape(1, -1)
        self.std = state["obs_normalizer._std"].to(device).reshape(1, -1).clamp_min(1.0e-6)
        self.layers = [
            (state[f"mlp.{index}.weight"].to(device), state[f"mlp.{index}.bias"].to(device))
            for index in layer_indices
        ]

    def __call__(self, observation: torch.Tensor) -> torch.Tensor:
        value = (observation - self.mean) / (self.std + 1.0e-2)
        for weight, bias in self.layers[:-1]:
            value = F.elu(F.linear(value, weight, bias))
        weight, bias = self.layers[-1]
        return F.linear(value, weight, bias)


def _ensure_stability_action_buffers(env) -> None:
    action = env.action_manager.action
    if not hasattr(env, "mixed_stability_prev_action_delta") or env.mixed_stability_prev_action_delta.shape != action.shape:
        env.mixed_stability_prev_action_delta = torch.zeros_like(action)
        env.mixed_stability_action_delta_valid = torch.zeros(
            env.scene.num_envs, device=env.device, dtype=torch.bool
        )


def reset_mixed_stability_action_buffers(env, env_ids: torch.Tensor) -> None:
    _ensure_stability_action_buffers(env)
    env.mixed_stability_prev_action_delta[env_ids] = 0.0
    env.mixed_stability_action_delta_valid[env_ids] = False


def grouped_action_rate_l2(env, joint_weights: tuple[float, ...] = STABILITY_ACTION_WEIGHTS) -> torch.Tensor:
    delta = env.action_manager.action - env.action_manager.prev_action
    weights = torch.as_tensor(joint_weights, device=env.device, dtype=delta.dtype).unsqueeze(0)
    return torch.sum(torch.square(delta) * weights, dim=1)


def grouped_action_accel_l2(env, joint_weights: tuple[float, ...] = STABILITY_ACTION_WEIGHTS) -> torch.Tensor:
    _ensure_stability_action_buffers(env)
    delta = env.action_manager.action - env.action_manager.prev_action
    accel = delta - env.mixed_stability_prev_action_delta
    weights = torch.as_tensor(joint_weights, device=env.device, dtype=delta.dtype).unsqueeze(0)
    penalty = torch.sum(torch.square(accel) * weights, dim=1)
    penalty = torch.where(env.mixed_stability_action_delta_valid, penalty, torch.zeros_like(penalty))
    env.mixed_stability_prev_action_delta[:] = delta
    env.mixed_stability_action_delta_valid[:] = True
    return penalty


def base_roll_pitch_ang_vel_l2(
    env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    return torch.sum(torch.square(asset.data.root_ang_vel_b[:, :2]), dim=1)


def base_lateral_lin_vel_l2(
    env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    return torch.sum(torch.square(asset.data.root_lin_vel_b[:, :2]), dim=1)


def checkpoint_action_anchor_l2(
    env, joint_weights: tuple[float, ...] = STABILITY_ANCHOR_WEIGHTS
) -> torch.Tensor:
    checkpoint = str(env.cfg.wall_brush_stability_anchor_checkpoint)
    if not hasattr(env, "mixed_stability_anchor_actor") or env.mixed_stability_anchor_path != checkpoint:
        if not Path(checkpoint).is_file():
            raise FileNotFoundError(f"stability anchor checkpoint does not exist: {checkpoint}")
        env.mixed_stability_anchor_actor = _FrozenCheckpointActor(checkpoint, torch.device(env.device))
        env.mixed_stability_anchor_path = checkpoint
    observation = env.obs_buf["policy"] if not torch.is_tensor(env.obs_buf) else env.obs_buf
    with torch.inference_mode():
        anchor_action = env.mixed_stability_anchor_actor(observation)
    delta = env.action_manager.action - anchor_action
    weights = torch.as_tensor(joint_weights, device=env.device, dtype=delta.dtype).unsqueeze(0)
    return torch.sum(torch.square(delta) * weights, dim=1) / weights.sum().clamp_min(1.0)


def wall_brush_axis_command_obs(env) -> torch.Tensor:
    """Encode the selected horizontal or vertical expert family as a one-hot command."""

    horizontal_count = int(getattr(env.cfg, "wall_brush_horizontal_motion_count", HORIZONTAL_MOTION_COUNT))
    command = torch.zeros((env.scene.num_envs, 2), device=env.device, dtype=torch.float32)
    motion_ids = getattr(env, "motion_ids", None)
    if motion_ids is None:
        command[:, 0] = 1.0
        return command
    vertical = motion_ids.to(device=env.device, dtype=torch.long) >= horizontal_count
    command[:, 0] = (~vertical).float()
    command[:, 1] = vertical.float()
    return command


@configclass
class MixedCleanCommandedObservationsCfg(ObservationsCfg):
    @configclass
    class PolicyCfg(ObservationsCfg.PolicyCfg):
        wall_brush_axis_command = ObsTerm(func=wall_brush_axis_command_obs)

    policy: PolicyCfg = PolicyCfg()


@configclass
class G1MixedCleanCommandedWallBrushEnvCfg(
    G1WallBrushNoWallCollisionDreamControlKimodoFingertipVelocityMatchedAntiJitterEnvCfg
):
    """Clean 210-prior task for a single command-conditioned horizontal/vertical policy."""

    observations: MixedCleanCommandedObservationsCfg = MixedCleanCommandedObservationsCfg()

    def __post_init__(self):
        super().__post_init__()
        self.ref_motions_path = MIXED_WALL_BRUSH_PRIOR
        self.wall_brush_stroke_axis = "mixed_commanded"
        self.wall_brush_horizontal_motion_count = HORIZONTAL_MOTION_COUNT
        self.wall_brush_expected_motion_count = 210


@configclass
class MixedCleanCommandedStabilityEventCfg(WallBrushKimodoNoRetreatEventCfg):
    reset_stability_action_buffers = EventTerm(
        func=reset_mixed_stability_action_buffers,
        mode="reset",
    )


@configclass
class G1MixedCleanCommandedWallBrushStabilityFineTuneRewards(
    G1WallBrushDreamControlKimodoFingertipVelocityMatchedAntiJitterRewards
):
    """Physics-aware stability terms while preserving the frozen mixed policy's task actions."""

    action_rate_l2 = None
    action_accel_l2 = None
    grouped_action_rate = RewTerm(func=grouped_action_rate_l2, weight=-0.024)
    grouped_action_accel = RewTerm(func=grouped_action_accel_l2, weight=-0.012)
    base_roll_pitch_ang_vel = RewTerm(func=base_roll_pitch_ang_vel_l2, weight=-0.45)
    base_lateral_lin_vel = RewTerm(func=base_lateral_lin_vel_l2, weight=-0.18)
    lower_body_joint_vel = RewTerm(
        func=mdp.joint_vel_l2,
        weight=-0.002,
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=JointNamesOrder[:13], preserve_order=True),
        },
    )
    left_arm_joint_prior = RewTerm(
        func=joint_deviation_ref_l1,
        weight=-0.22,
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=JointNamesOrder, preserve_order=True),
            "joint_mask": LEFT_ARM_JOINTS_MASK,
        },
    )
    feet_slide = RewTerm(
        func=foot_slip_from_reset_penalty,
        weight=-0.35,
        params={"scale": 0.08, "active_only": False},
    )
    base_drift = RewTerm(
        func=base_drift_penalty,
        weight=-0.75,
        params={"xy_scale": 0.18, "z_scale": 0.24},
    )
    checkpoint_action_anchor = RewTerm(func=checkpoint_action_anchor_l2, weight=-0.35)


@configclass
class G1MixedCleanCommandedWallBrushStabilityFineTuneEnvCfg(G1MixedCleanCommandedWallBrushEnvCfg):
    """Isolated small-step PPO task for reducing mixed-policy whole-body sway."""

    rewards: G1MixedCleanCommandedWallBrushStabilityFineTuneRewards = (
        G1MixedCleanCommandedWallBrushStabilityFineTuneRewards()
    )
    events: MixedCleanCommandedStabilityEventCfg = MixedCleanCommandedStabilityEventCfg()
    wall_brush_stability_anchor_checkpoint: str = STABILITY_ANCHOR_CHECKPOINT

    def __post_init__(self):
        super().__post_init__()
        self.wall_brush_stability_anchor_checkpoint = os.environ.get(
            "WALL_BRUSH_STABILITY_ANCHOR", self.wall_brush_stability_anchor_checkpoint
        )
