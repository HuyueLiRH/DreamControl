# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Sequence-robust fine-tuning task for the command-conditioned wall-brush policy."""

import torch

from isaaclab.assets import Articulation
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass
import isaaclab.utils.math as math_utils

from isaaclab_tasks.manager_based.motion_tracking.g1.motion_tracking_env import (
    target_ref,
)
from isaaclab_tasks.utils.motion_lib.motion_lib_base import JointNamesOrder
from isaaclab_tasks.utils.wall_brush_sequence_sampling import sample_unique_family_motion_ids

from .motion_tracking_mixed_clean_commanded_wall_brush_env import (
    G1MixedCleanCommandedWallBrushStabilityFineTuneEnvCfg,
    G1MixedCleanCommandedWallBrushStabilityFineTuneRewards,
    MixedCleanCommandedObservationsCfg,
    MixedCleanCommandedStabilityEventCfg,
)
from .motion_tracking_wall_brush_env import (
    FOOT_LINKS,
    WallBrushDreamControlTerminationsCfg,
    _foot_xy_local,
    _root_pos_local,
    reset_wall_brush_success_buffers,
    reset_root_state_for_motion,
)


MAX_SEQUENCE_STROKES = 6
DEFAULT_SEGMENT_DURATION_S = 10.0


def _sequence_steps_per_stroke(env) -> int:
    duration = float(getattr(env.cfg, "sequence_segment_duration_s", DEFAULT_SEGMENT_DURATION_S))
    return max(1, int(round(duration / env.step_dt)))


def _ensure_sequence_runtime(env) -> None:
    num_envs = env.scene.num_envs
    shape = (num_envs, MAX_SEQUENCE_STROKES)
    if not hasattr(env, "sequence_motion_ids") or env.sequence_motion_ids.shape != shape:
        env.sequence_motion_ids = torch.zeros(shape, device=env.device, dtype=torch.long)
        env.sequence_lengths = torch.ones(num_envs, device=env.device, dtype=torch.long)
        env.sequence_stroke_index = torch.zeros(num_envs, device=env.device, dtype=torch.long)
        env.sequence_start_step = torch.zeros(num_envs, device=env.device, dtype=torch.long)
        env.sequence_position_offset = torch.zeros(num_envs, device=env.device, dtype=torch.long)
        env.sequence_pending_restore_mask = torch.zeros(num_envs, device=env.device, dtype=torch.bool)
        env.sequence_pending_handoff_index = torch.zeros(num_envs, device=env.device, dtype=torch.long)
        env.sequence_reset_in_progress = torch.zeros(num_envs, device=env.device, dtype=torch.bool)
    capacity = int(getattr(env.cfg, "handoff_buffer_capacity", 16_384))
    action_dim = int(env.action_manager.total_action_dim)
    asset: Articulation = env.scene["robot"]
    articulation_joint_count = int(asset.data.joint_pos.shape[1])
    if (
        not hasattr(env, "sequence_handoff_root_state")
        or env.sequence_handoff_root_state.shape[0] != capacity
        or env.sequence_handoff_joint_pos.shape[1] != articulation_joint_count
        or not hasattr(env, "sequence_handoff_wall_brush_prev_tip_pos")
    ):
        env.sequence_handoff_root_state = torch.zeros((capacity, 13), device=env.device)
        env.sequence_handoff_joint_pos = torch.zeros((capacity, articulation_joint_count), device=env.device)
        env.sequence_handoff_joint_vel = torch.zeros((capacity, articulation_joint_count), device=env.device)
        env.sequence_handoff_action = torch.zeros((capacity, action_dim), device=env.device)
        env.sequence_handoff_prev_action = torch.zeros((capacity, action_dim), device=env.device)
        env.sequence_handoff_remaining_ids = torch.zeros(
            (capacity, MAX_SEQUENCE_STROKES), device=env.device, dtype=torch.long
        )
        env.sequence_handoff_remaining_lengths = torch.ones(capacity, device=env.device, dtype=torch.long)
        env.sequence_handoff_sequence_position = torch.zeros(capacity, device=env.device, dtype=torch.long)
        env.sequence_handoff_initial_root_pos = torch.zeros((capacity, 3), device=env.device)
        env.sequence_handoff_initial_foot_xy = torch.zeros(
            (capacity, len(FOOT_LINKS), 2), device=env.device
        )
        env.sequence_handoff_wall_brush_prev_tip_pos = torch.zeros((capacity, 3), device=env.device)
        env.sequence_handoff_wall_brush_prev_tip_vel = torch.zeros((capacity, 3), device=env.device)
        env.sequence_handoff_wall_brush_prev_tip_accel = torch.zeros((capacity, 3), device=env.device)
        env.sequence_handoff_wall_brush_tip_history_count = torch.zeros(
            capacity, device=env.device, dtype=torch.long
        )
        env.sequence_handoff_wall_brush_prev_action_delta = torch.zeros(
            (capacity, action_dim), device=env.device
        )
        env.sequence_handoff_wall_brush_action_delta_valid = torch.zeros(
            capacity, device=env.device, dtype=torch.bool
        )
        env.sequence_handoff_mixed_stability_prev_action_delta = torch.zeros(
            (capacity, action_dim), device=env.device
        )
        env.sequence_handoff_mixed_stability_action_delta_valid = torch.zeros(
            capacity, device=env.device, dtype=torch.bool
        )
        env.sequence_handoff_wall_brush_initial_base_to_wall_distance = torch.zeros(
            capacity, device=env.device
        )
        env.sequence_handoff_wall_brush_initial_hand_target_error = torch.zeros(
            capacity, device=env.device
        )
        env.sequence_handoff_priority = torch.ones(capacity, device=env.device)
        env.sequence_handoff_buffer_size = 0
        env.sequence_handoff_buffer_cursor = 0
    env.wall_brush_sequence_motion_state = lambda time_offset=0.0: sequence_motion_state(
        env, time_offset=time_offset
    )


def _capture_handoff_history(env, slots: torch.Tensor, env_ids: torch.Tensor) -> None:
    history_names = (
        "wall_brush_prev_tip_pos",
        "wall_brush_prev_tip_vel",
        "wall_brush_prev_tip_accel",
        "wall_brush_tip_history_count",
        "wall_brush_prev_action_delta",
        "wall_brush_action_delta_valid",
        "mixed_stability_prev_action_delta",
        "mixed_stability_action_delta_valid",
        "wall_brush_initial_base_to_wall_distance",
        "wall_brush_initial_hand_target_error",
    )
    for name in history_names:
        source = getattr(env, name, None)
        if torch.is_tensor(source):
            getattr(env, f"sequence_handoff_{name}")[slots] = source[env_ids]


def _restore_handoff_history(env, restore_ids: torch.Tensor, sampled: torch.Tensor) -> None:
    history_names = (
        "wall_brush_prev_tip_pos",
        "wall_brush_prev_tip_vel",
        "wall_brush_prev_tip_accel",
        "wall_brush_tip_history_count",
        "wall_brush_prev_action_delta",
        "wall_brush_action_delta_valid",
        "mixed_stability_prev_action_delta",
        "mixed_stability_action_delta_valid",
        "wall_brush_initial_base_to_wall_distance",
        "wall_brush_initial_hand_target_error",
    )
    for name in history_names:
        destination = getattr(env, name, None)
        if torch.is_tensor(destination):
            destination[restore_ids] = getattr(env, f"sequence_handoff_{name}")[sampled]


def _sequence_episode_steps(env) -> torch.Tensor:
    """Return episode age while masking Isaac Lab's stale age during reset events."""

    episode_steps = env.__dict__.get("episode_length_buf")
    if episode_steps is None:
        return torch.zeros(env.scene.num_envs, device=env.device, dtype=torch.long)
    reset_mask = getattr(env, "sequence_reset_in_progress", None)
    if reset_mask is None:
        return episode_steps
    return torch.where(reset_mask, torch.zeros_like(episode_steps), episode_steps)


def _sample_sequence_ids(env, env_ids: torch.Tensor) -> None:
    min_strokes = int(getattr(env.cfg, "sequence_min_strokes", 1))
    max_strokes = int(getattr(env.cfg, "sequence_max_strokes", 1))
    if not 1 <= min_strokes <= max_strokes <= MAX_SEQUENCE_STROKES:
        raise ValueError("sequence stroke range must satisfy 1 <= min <= max <= 6")
    horizontal_count = int(env.cfg.wall_brush_horizontal_motion_count)
    total_motions = int(env.total_motions)
    if not 0 < horizontal_count < total_motions:
        raise ValueError("mixed sequence task requires both horizontal and vertical motions")

    count = len(env_ids)
    lengths = torch.randint(min_strokes, max_strokes + 1, (count,), device=env.device)
    family = torch.randint(0, 3, (count,), device=env.device)
    horizontal, vertical = sample_unique_family_motion_ids(
        batch_size=count,
        total_motion_count=total_motions,
        horizontal_motion_count=horizontal_count,
        sample_width=MAX_SEQUENCE_STROKES,
        device=env.device,
    )
    start_horizontal = torch.rand(count, device=env.device) < 0.5
    positions = torch.arange(MAX_SEQUENCE_STROKES, device=env.device).unsqueeze(0)
    mixed_horizontal = (positions.remainder(2) == 0) == start_horizontal.unsqueeze(1)
    sampled = torch.where(mixed_horizontal, horizontal, vertical)
    sampled = torch.where((family == 0).unsqueeze(1), horizontal, sampled)
    sampled = torch.where((family == 1).unsqueeze(1), vertical, sampled)

    env.sequence_motion_ids[env_ids] = sampled
    env.sequence_lengths[env_ids] = lengths
    env.sequence_stroke_index[env_ids] = 0
    steps_per_stroke = _sequence_steps_per_stroke(env)
    min_remaining_s = float(getattr(env.cfg, "sequence_random_phase_min_remaining_s", 2.0))
    max_start_step = max(0, steps_per_stroke - int(round(min_remaining_s / env.step_dt)))
    random_phase_ratio = float(getattr(env.cfg, "sequence_random_phase_reset_ratio", 0.0))
    random_phase_mask = torch.rand(count, device=env.device) < random_phase_ratio
    sampled_start_steps = torch.randint(0, max_start_step + 1, (count,), device=env.device)
    start_steps = torch.where(random_phase_mask, sampled_start_steps, torch.zeros_like(sampled_start_steps))
    env.sequence_start_step[env_ids] = start_steps
    env.sequence_position_offset[env_ids] = 0


def _joint_ids(asset: Articulation) -> list[int]:
    return [asset.joint_names.index(name) for name in JointNamesOrder]


def _capture_handoff_states(
    env,
    env_ids: torch.Tensor,
    next_index: torch.Tensor,
) -> None:
    """Store healthy policy-generated boundary states in a GPU ring buffer."""

    _ensure_sequence_runtime(env)
    if len(env_ids) == 0:
        return
    asset: Articulation = env.scene["robot"]
    root_state = asset.data.root_state_w[env_ids].clone()
    root_state[:, :3] -= env.scene.env_origins[env_ids]
    root_quat = math_utils.quat_unique(root_state[:, 3:7])
    root_cos_z = math_utils.matrix_from_quat(root_quat)[:, 2, 2]
    root_local = _root_pos_local(env)[env_ids]
    foot_xy = _foot_xy_local(env)[env_ids]
    initial_root = (
        env.wall_brush_initial_root_pos[env_ids]
        if hasattr(env, "wall_brush_initial_root_pos")
        else root_local
    )
    initial_feet = (
        env.wall_brush_initial_foot_xy[env_ids]
        if hasattr(env, "wall_brush_initial_foot_xy")
        else foot_xy
    )
    root_drift = torch.norm(root_local[:, :2] - initial_root[:, :2], dim=1)
    foot_slip = torch.norm(foot_xy - initial_feet, dim=2).max(dim=1).values
    healthy = (
        (root_local[:, 2] >= 0.65)
        & (root_cos_z >= 0.98480775)
        & (root_drift <= 0.12)
        & (foot_slip <= 0.05)
    )
    if not torch.any(healthy):
        return

    env_ids = env_ids[healthy]
    next_index = next_index[healthy]
    root_state = root_state[healthy]
    root_drift = root_drift[healthy]
    foot_slip = foot_slip[healthy]
    root_cos_z = root_cos_z[healthy]
    initial_root = initial_root[healthy]
    initial_feet = initial_feet[healthy]
    capacity = env.sequence_handoff_root_state.shape[0]
    if len(env_ids) > capacity:
        env_ids = env_ids[:capacity]
        next_index = next_index[:capacity]
        root_state = root_state[:capacity]
        root_drift = root_drift[:capacity]
        foot_slip = foot_slip[:capacity]
        root_cos_z = root_cos_z[:capacity]
        initial_root = initial_root[:capacity]
        initial_feet = initial_feet[:capacity]
    count = len(env_ids)
    slots = (
        torch.arange(count, device=env.device) + int(env.sequence_handoff_buffer_cursor)
    ).remainder(capacity)
    env.sequence_handoff_root_state[slots] = root_state
    env.sequence_handoff_joint_pos[slots] = asset.data.joint_pos[env_ids]
    env.sequence_handoff_joint_vel[slots] = asset.data.joint_vel[env_ids]
    env.sequence_handoff_action[slots] = env.action_manager.action[env_ids]
    env.sequence_handoff_prev_action[slots] = env.action_manager.prev_action[env_ids]
    _capture_handoff_history(env, slots, env_ids)
    remaining_lengths = env.sequence_lengths[env_ids] - next_index
    remaining_ids = torch.zeros((count, MAX_SEQUENCE_STROKES), device=env.device, dtype=torch.long)
    for offset in range(MAX_SEQUENCE_STROKES):
        source_index = (next_index + offset).clamp(max=MAX_SEQUENCE_STROKES - 1)
        values = env.sequence_motion_ids[env_ids, source_index]
        remaining_ids[:, offset] = torch.where(offset < remaining_lengths, values, torch.zeros_like(values))
    env.sequence_handoff_remaining_ids[slots] = remaining_ids
    env.sequence_handoff_remaining_lengths[slots] = remaining_lengths
    sequence_position = env.sequence_position_offset[env_ids] + next_index
    env.sequence_handoff_sequence_position[slots] = sequence_position
    env.sequence_handoff_initial_root_pos[slots] = initial_root
    env.sequence_handoff_initial_foot_xy[slots] = initial_feet
    next_motion_id = remaining_ids[:, 0]
    vertical = next_motion_id >= int(env.cfg.wall_brush_horizontal_motion_count)
    hard_case = ((sequence_position == 2) & vertical) | ((sequence_position == 5) & ~vertical)
    tilt_scale = (1.0 - root_cos_z).clamp_min(0.0) / (1.0 - 0.98480775)
    priority = 1.0 + tilt_scale + root_drift / 0.10 + foot_slip / 0.05 + 4.0 * hard_case.float()
    env.sequence_handoff_priority[slots] = priority.clamp(min=0.1, max=12.0)
    env.sequence_handoff_buffer_cursor = (int(env.sequence_handoff_buffer_cursor) + count) % capacity
    env.sequence_handoff_buffer_size = min(capacity, int(env.sequence_handoff_buffer_size) + count)


def _restore_handoff_states(env, env_ids: torch.Tensor) -> torch.Tensor:
    """Select prioritized handoff states and replace sampled sequence starts."""

    _ensure_sequence_runtime(env)
    env.sequence_pending_restore_mask[env_ids] = False
    size = int(env.sequence_handoff_buffer_size)
    ratio = float(getattr(env.cfg, "handoff_buffer_reset_ratio", 0.0))
    if size == 0 or ratio <= 0.0:
        return env_ids[:0]
    restore_mask = torch.rand(len(env_ids), device=env.device) < ratio
    restore_ids = env_ids[restore_mask]
    if len(restore_ids) == 0:
        return restore_ids
    priorities = env.sequence_handoff_priority[:size].clamp_min(1.0e-4)
    sampled = torch.multinomial(priorities, len(restore_ids), replacement=True)
    env.sequence_pending_restore_mask[restore_ids] = True
    env.sequence_pending_handoff_index[restore_ids] = sampled
    env.sequence_motion_ids[restore_ids] = env.sequence_handoff_remaining_ids[sampled]
    env.sequence_lengths[restore_ids] = env.sequence_handoff_remaining_lengths[sampled]
    env.sequence_stroke_index[restore_ids] = 0
    env.sequence_start_step[restore_ids] = 0
    env.sequence_position_offset[restore_ids] = env.sequence_handoff_sequence_position[sampled]
    env.motion_ids[restore_ids] = env.sequence_motion_ids[restore_ids, 0]
    env.start_motion_times[restore_ids] = 0.0
    return restore_ids


def reset_sequence_robot_joints(
    env,
    env_ids: torch.Tensor,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", joint_names=JointNamesOrder, preserve_order=True),
) -> None:
    """Sample one sequence and physically initialize only its first stroke."""

    _ensure_sequence_runtime(env)
    _sample_sequence_ids(env, env_ids)
    first_ids = env.sequence_motion_ids[env_ids, 0]
    env.motion_ids[env_ids] = first_ids
    start_times = env.sequence_start_step[env_ids].to(dtype=torch.float32) * env.step_dt
    env.start_motion_times[env_ids] = start_times
    motion = env.motion_lib.get_motion_state(
        first_ids,
        start_times,
    )
    asset: Articulation = env.scene[asset_cfg.name]
    joint_pos = asset.data.default_joint_pos[env_ids].clone()
    joint_vel = asset.data.default_joint_vel[env_ids].clone()
    joint_ids = torch.as_tensor(asset_cfg.joint_ids, device=env.device, dtype=torch.long)
    joint_pos[:, joint_ids] = motion["dof_pos"]
    asset.write_joint_state_to_sim(joint_pos, joint_vel, env_ids=env_ids)
    restore_ids = _restore_handoff_states(env, env_ids)
    if len(restore_ids) > 0:
        sampled = env.sequence_pending_handoff_index[restore_ids]
        restored_pos = env.sequence_handoff_joint_pos[sampled]
        restored_vel = env.sequence_handoff_joint_vel[sampled]
        asset.write_joint_state_to_sim(restored_pos, restored_vel, env_ids=restore_ids)


def reset_sequence_root_state(env, env_ids: torch.Tensor) -> None:
    """Restore a real handoff root state or use the first prior's canonical root."""

    _ensure_sequence_runtime(env)
    restore_mask = env.sequence_pending_restore_mask[env_ids]
    canonical_ids = env_ids[~restore_mask]
    if len(canonical_ids) > 0:
        reset_root_state_for_motion(env, canonical_ids, offset_z=0.0)
    restore_ids = env_ids[restore_mask]
    if len(restore_ids) == 0:
        return
    asset: Articulation = env.scene["robot"]
    sampled = env.sequence_pending_handoff_index[restore_ids]
    root_state = env.sequence_handoff_root_state[sampled].clone()
    root_state[:, :3] += env.scene.env_origins[restore_ids]
    asset.write_root_pose_to_sim(root_state[:, :7], env_ids=restore_ids)
    asset.write_root_velocity_to_sim(root_state[:, 7:13], env_ids=restore_ids)


def sequence_motion_state(env, time_offset: float = 0.0):
    """Resolve current or future references across sequence boundaries."""

    _ensure_sequence_runtime(env)
    steps_per_stroke = _sequence_steps_per_stroke(env)
    duration = steps_per_stroke * env.step_dt
    offset_steps_float = float(time_offset) / env.step_dt
    offset_steps = int(round(offset_steps_float))
    if abs(offset_steps_float - offset_steps) > 1.0e-5:
        raise ValueError("sequence reference offsets must be an exact multiple of env.step_dt")
    episode_steps = _sequence_episode_steps(env)
    absolute_step = episode_steps + env.sequence_start_step
    committed_index = env.sequence_stroke_index
    local_step = absolute_step - committed_index * steps_per_stroke
    if offset_steps == 0:
        stroke_index = committed_index
        target_local_step = local_step
    else:
        future_local_step = local_step + offset_steps
        index_advance = torch.div(future_local_step.clamp_min(0), steps_per_stroke, rounding_mode="floor")
        stroke_index = committed_index + index_advance
        target_local_step = future_local_step - index_advance * steps_per_stroke
    last_index = (env.sequence_lengths - 1).clamp_min(0)
    beyond_last = stroke_index > last_index
    stroke_index = torch.minimum(stroke_index, last_index)
    target_local_step = torch.where(
        beyond_last,
        torch.full_like(target_local_step, steps_per_stroke),
        target_local_step,
    )
    motion_ids = env.sequence_motion_ids.gather(1, stroke_index.unsqueeze(1)).squeeze(1)
    local_time = target_local_step.to(dtype=torch.float32).clamp(0, steps_per_stroke) * env.step_dt
    local_time = local_time.clamp(max=duration)
    result = env.motion_lib.get_motion_state(motion_ids, local_time)
    return result


def advance_sequence_reference(env, env_ids: torch.Tensor) -> None:
    """Switch reference bookkeeping at a boundary without changing physical state."""

    _ensure_sequence_runtime(env)
    steps_per_stroke = _sequence_steps_per_stroke(env)
    absolute_step = _sequence_episode_steps(env)[env_ids] + env.sequence_start_step[env_ids]
    requested_index = torch.div(absolute_step, steps_per_stroke, rounding_mode="floor")
    last_index = env.sequence_lengths[env_ids] - 1
    next_index = torch.minimum(requested_index, last_index)
    changed = next_index > env.sequence_stroke_index[env_ids]
    if not torch.any(changed):
        return
    changed_ids = env_ids[changed]
    changed_index = next_index[changed]
    _capture_handoff_states(env, changed_ids, changed_index)
    env.sequence_stroke_index[changed_ids] = changed_index
    env.motion_ids[changed_ids] = env.sequence_motion_ids[changed_ids, changed_index]
    reset_wall_brush_success_buffers(env, changed_ids)
    local_step = absolute_step[changed].remainder(steps_per_stroke)
    env.start_motion_times[changed_ids] = (
        local_step.to(dtype=torch.float32) * env.step_dt
        - env.episode_length_buf[changed_ids].to(dtype=torch.float32) * env.step_dt
    )


def sequence_complete(env) -> torch.Tensor:
    """End each environment after its sampled number of strokes."""

    _ensure_sequence_runtime(env)
    absolute_step = _sequence_episode_steps(env) + env.sequence_start_step
    return absolute_step >= env.sequence_lengths * _sequence_steps_per_stroke(env)


def sequence_target_ref(env, time_offset: float = 0.0, visualize_markers: bool = False):
    """Return a target reference while preserving the mixed policy's tensor contract."""

    return target_ref(env, time_offset=time_offset, visualize_markers=visualize_markers)


def sequence_axis_command_obs(env, preview_duration_s: float = 0.4) -> torch.Tensor:
    """Blend the 2D H/V command toward the next stroke as future references cross the boundary."""

    _ensure_sequence_runtime(env)
    horizontal_count = int(env.cfg.wall_brush_horizontal_motion_count)
    steps_per_stroke = _sequence_steps_per_stroke(env)
    current_index = env.sequence_stroke_index
    last_index = (env.sequence_lengths - 1).clamp_min(0)
    next_index = torch.minimum(current_index + 1, last_index)
    current_ids = env.sequence_motion_ids.gather(1, current_index.unsqueeze(1)).squeeze(1)
    next_ids = env.sequence_motion_ids.gather(1, next_index.unsqueeze(1)).squeeze(1)

    current_vertical = current_ids >= horizontal_count
    next_vertical = next_ids >= horizontal_count
    current_command = torch.stack(((~current_vertical).float(), current_vertical.float()), dim=1)
    next_command = torch.stack(((~next_vertical).float(), next_vertical.float()), dim=1)

    absolute_step = _sequence_episode_steps(env) + env.sequence_start_step
    local_step = absolute_step - current_index * steps_per_stroke
    remaining_steps = (steps_per_stroke - local_step).clamp(min=0)
    preview_steps = max(1, int(round(preview_duration_s / env.step_dt)))
    blend = ((preview_steps - remaining_steps).clamp(min=0, max=preview_steps)).float()
    blend = blend / float(preview_steps)
    blend = torch.where(current_index < last_index, blend, torch.zeros_like(blend)).unsqueeze(1)
    return current_command * (1.0 - blend) + next_command * blend


def sequence_current_time_enc(env, n_freqs: int = 1):
    """Return the current reference-clock encoding for a sequence segment."""

    _ensure_sequence_runtime(env)
    duration = float(getattr(env.cfg, "sequence_segment_duration_s", DEFAULT_SEGMENT_DURATION_S))
    episode_steps = _sequence_episode_steps(env).to(dtype=torch.float32)
    start_steps = env.sequence_start_step.to(dtype=torch.float32)
    absolute_time = (
        episode_steps
        + start_steps
    ) * env.step_dt
    local_phase = torch.remainder(absolute_time, duration) / duration
    encodings = [local_phase]
    for index in range(n_freqs):
        encodings.append(torch.sin((2**index) * local_phase * 2.0 * torch.pi))
    return torch.stack(encodings, dim=1)


def _late_sequence_scale(env) -> torch.Tensor:
    _ensure_sequence_runtime(env)
    position = env.sequence_position_offset + env.sequence_stroke_index
    return 1.0 + 0.5 * position.to(dtype=torch.float32)


def sequence_late_torso_tilt_l2(env) -> torch.Tensor:
    """Penalize torso tilt more strongly after each completed stroke."""

    asset: Articulation = env.scene["robot"]
    root_quat = math_utils.quat_unique(asset.data.root_quat_w)
    root_cos_z = math_utils.matrix_from_quat(root_quat)[:, 2, 2]
    return (1.0 - root_cos_z.square()).clamp_min(0.0) * _late_sequence_scale(env)


def sequence_cumulative_root_drift_l2(env) -> torch.Tensor:
    """Measure normalized XY root displacement from the original sequence start."""

    if not hasattr(env, "wall_brush_initial_root_pos"):
        return torch.zeros(env.scene.num_envs, device=env.device)
    delta = _root_pos_local(env)[:, :2] - env.wall_brush_initial_root_pos[:, :2]
    return (torch.sum(delta.square(), dim=1) / 0.10**2) * _late_sequence_scale(env)


def sequence_cumulative_foot_displacement_l2(env) -> torch.Tensor:
    """Measure normalized maximum foot displacement from the original sequence start."""

    if not hasattr(env, "wall_brush_initial_foot_xy"):
        return torch.zeros(env.scene.num_envs, device=env.device)
    displacement = torch.norm(_foot_xy_local(env) - env.wall_brush_initial_foot_xy, dim=2)
    return (displacement.max(dim=1).values.square() / 0.05**2) * _late_sequence_scale(env)


def sequence_handoff_action_jump_l2(env, window_steps: int = 5) -> torch.Tensor:
    """Penalize the action discontinuity during the first steps after a handoff."""

    _ensure_sequence_runtime(env)
    local_step = (
        env.episode_length_buf + env.sequence_start_step
    ).remainder(_sequence_steps_per_stroke(env))
    position = env.sequence_position_offset + env.sequence_stroke_index
    active = (position > 0) & (local_step > 0) & (local_step <= window_steps)
    jump = torch.sum((env.action_manager.action - env.action_manager.prev_action).square(), dim=1)
    return torch.where(active, jump, torch.zeros_like(jump))


def _successful_completion_mask(env) -> torch.Tensor:
    success = getattr(
        env,
        "wall_brush_countable_success",
        torch.zeros(env.scene.num_envs, device=env.device, dtype=torch.bool),
    ).bool()
    reset_terminated = getattr(
        env,
        "reset_terminated",
        torch.zeros(env.scene.num_envs, device=env.device, dtype=torch.bool),
    ).bool()
    return success & (~reset_terminated)


def sequence_stroke_completion_bonus(env) -> torch.Tensor:
    """Emit one integrated reward-rate bonus for a successful non-final stroke."""

    _ensure_sequence_runtime(env)
    absolute_step = env.episode_length_buf + env.sequence_start_step
    steps = _sequence_steps_per_stroke(env)
    end_step = env.sequence_lengths * steps
    boundary = (absolute_step > 0) & (absolute_step.remainder(steps) == 0) & (absolute_step < end_step)
    return (boundary & _successful_completion_mask(env)).float()


def sequence_episode_completion_bonus(env) -> torch.Tensor:
    """Emit one integrated reward-rate bonus after the final successful stroke."""

    _ensure_sequence_runtime(env)
    absolute_step = env.episode_length_buf + env.sequence_start_step
    boundary = absolute_step >= env.sequence_lengths * _sequence_steps_per_stroke(env)
    return (boundary & _successful_completion_mask(env)).float()


@configclass
class SequenceRobustObservationsCfg(MixedCleanCommandedObservationsCfg):
    @configclass
    class PolicyCfg(MixedCleanCommandedObservationsCfg.PolicyCfg):
        wall_brush_axis_command = ObsTerm(func=sequence_axis_command_obs)
        target_ref_curr = ObsTerm(func=sequence_target_ref)
        target_ref_t_plus_0p1 = ObsTerm(func=sequence_target_ref, params={"time_offset": 0.1})
        target_ref_t_plus_0p2 = ObsTerm(func=sequence_target_ref, params={"time_offset": 0.2})
        target_ref_t_plus_0p3 = ObsTerm(func=sequence_target_ref, params={"time_offset": 0.3})
        target_ref_t_plus_0p4 = ObsTerm(func=sequence_target_ref, params={"time_offset": 0.4})
        current_time = ObsTerm(func=sequence_current_time_enc)

    policy: PolicyCfg = PolicyCfg()


@configclass
class SequenceRobustEventCfg(MixedCleanCommandedStabilityEventCfg):
    reset_robot_joints = EventTerm(
        func=reset_sequence_robot_joints,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg(
                "robot", joint_names=JointNamesOrder, preserve_order=True
            )
        },
    )
    reset_base = EventTerm(func=reset_sequence_root_state, mode="reset")
    advance_sequence = EventTerm(
        func=advance_sequence_reference,
        mode="interval",
        interval_range_s=(0.02, 0.02),
        is_global_time=False,
    )


@configclass
class SequenceRobustTerminationsCfg(WallBrushDreamControlTerminationsCfg):
    time_out = DoneTerm(func=sequence_complete, time_out=True)


@configclass
class G1MixedCleanCommandedWallBrushSequenceRobustRewards(
    G1MixedCleanCommandedWallBrushStabilityFineTuneRewards
):
    sequence_late_torso_tilt = RewTerm(func=sequence_late_torso_tilt_l2, weight=-0.30)
    sequence_cumulative_root_drift = RewTerm(
        func=sequence_cumulative_root_drift_l2, weight=-0.15
    )
    sequence_cumulative_foot_displacement = RewTerm(
        func=sequence_cumulative_foot_displacement_l2, weight=-0.20
    )
    sequence_handoff_action_jump = RewTerm(func=sequence_handoff_action_jump_l2, weight=-0.04)
    sequence_stroke_completion = RewTerm(func=sequence_stroke_completion_bonus, weight=20.0)
    sequence_episode_completion = RewTerm(func=sequence_episode_completion_bonus, weight=60.0)


@configclass
class G1MixedCleanCommandedWallBrushSequenceRobustV1EnvCfg(
    G1MixedCleanCommandedWallBrushStabilityFineTuneEnvCfg
):
    """Up to six consecutive 10-second strokes with one physical reset."""

    observations: SequenceRobustObservationsCfg = SequenceRobustObservationsCfg()
    events: SequenceRobustEventCfg = SequenceRobustEventCfg()
    terminations: SequenceRobustTerminationsCfg = SequenceRobustTerminationsCfg()
    rewards: G1MixedCleanCommandedWallBrushSequenceRobustRewards = (
        G1MixedCleanCommandedWallBrushSequenceRobustRewards()
    )
    sequence_segment_duration_s: float = DEFAULT_SEGMENT_DURATION_S
    sequence_min_strokes: int = 1
    sequence_max_strokes: int = 1
    sequence_random_phase_reset_ratio: float = 0.0
    sequence_random_phase_min_remaining_s: float = 2.0
    handoff_buffer_capacity: int = 16_384
    handoff_buffer_reset_ratio: float = 0.0

    def __post_init__(self):
        super().__post_init__()
        self.episode_length_s = 60.0


class SequenceRobustWallBrushEnv(ManagerBasedRLEnv):
    """Manager-based environment that restores policy history after handoff resets."""

    def _reset_idx(self, env_ids):
        env_ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        _ensure_sequence_runtime(self)
        self.sequence_reset_in_progress[env_ids] = True
        super()._reset_idx(env_ids)
        restore_ids = env_ids[self.sequence_pending_restore_mask[env_ids]]
        if len(restore_ids) > 0:
            sampled = self.sequence_pending_handoff_index[restore_ids]
            self.action_manager._action[restore_ids] = self.sequence_handoff_action[sampled]
            self.action_manager._prev_action[restore_ids] = self.sequence_handoff_prev_action[sampled]
            _restore_handoff_history(self, restore_ids, sampled)
            if hasattr(self, "wall_brush_initial_root_pos"):
                self.wall_brush_initial_root_pos[restore_ids] = self.sequence_handoff_initial_root_pos[sampled]
            if hasattr(self, "wall_brush_initial_foot_xy"):
                self.wall_brush_initial_foot_xy[restore_ids] = self.sequence_handoff_initial_foot_xy[sampled]
        self.sequence_reset_in_progress[env_ids] = False
