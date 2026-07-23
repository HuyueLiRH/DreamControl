#!/usr/bin/env python3
"""Collect two-teacher DAgger corrections from states visited by the mixed student."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

from isaaclab.app import AppLauncher

import cli_args  # isort: skip


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--task", required=True)
parser.add_argument("--agent", default="rsl_rl_cfg_entry_point")
parser.add_argument("--num_envs", type=int, default=210)
parser.add_argument("--num_steps", type=int, default=500)
parser.add_argument("--seed", type=int, default=7)
parser.add_argument("--student_checkpoint", required=True)
parser.add_argument("--horizontal_teacher_checkpoint", required=True)
parser.add_argument("--vertical_teacher_checkpoint", required=True)
parser.add_argument("--base_horizontal_dataset", required=True)
parser.add_argument("--base_vertical_dataset", required=True)
parser.add_argument("--output_dir", required=True)
parser.add_argument("--teacher_blend", type=float, default=0.25)
parser.add_argument("--stride", type=int, default=2)
parser.add_argument("--round_index", type=int, default=1)
cli_args.add_rsl_rl_args(parser)
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
sys.argv = [sys.argv[0]] + hydra_args

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym
import torch
import torch.nn.functional as F

from isaaclab.assets import Articulation
from isaaclab.envs import DirectMARLEnv, DirectMARLEnvCfg, DirectRLEnvCfg, ManagerBasedRLEnvCfg, multi_agent_to_single_agent
from isaaclab_rl.rsl_rl import RslRlBaseRunnerCfg, RslRlVecEnvWrapper

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils.hydra import hydra_task_config
from isaaclab_tasks.utils.motion_lib.motion_lib_base import JointNamesOrder

from wall_brush_distillation_contract import (
    ACTION_DIM,
    HORIZONTAL_MOTION_COUNT,
    MIXED_MOTION_COUNT,
    NORMALIZATION_EPS,
    STUDENT_OBSERVATION_DIM,
    TEACHER_OBSERVATION_DIM,
    VERTICAL_MOTION_COUNT,
    validate_dagger_round_lineage,
    validate_teacher_dataset_metadata,
)


def _torch_load(path: str | Path, device="cpu"):
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=device)


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_collection_lineage(
    student_checkpoint: str | Path,
    horizontal_dataset: str | Path,
    vertical_dataset: str | Path,
    round_index: int,
) -> dict:
    student = _torch_load(student_checkpoint)
    distillation = student.get("infos", {}).get("distillation")
    if not isinstance(distillation, dict):
        raise ValueError("student checkpoint is missing distillation lineage metadata")
    expected_dataset_hashes = {
        "horizontal_dataset_sha256": sha256_file(horizontal_dataset),
        "vertical_dataset_sha256": sha256_file(vertical_dataset),
    }
    for key, expected_sha in expected_dataset_hashes.items():
        if distillation.get(key) != expected_sha:
            raise ValueError(f"student checkpoint {key} does not match the active base dataset")

    horizontal = _torch_load(horizontal_dataset)
    vertical = _torch_load(vertical_dataset)
    horizontal_dagger = horizontal.get("metadata", {}).get("dagger")
    vertical_dagger = vertical.get("metadata", {}).get("dagger")
    if round_index == 1:
        if horizontal_dagger is not None or vertical_dagger is not None:
            raise ValueError("round 1 student must use original non-DAgger teacher datasets")
    else:
        if not isinstance(horizontal_dagger, dict) or not isinstance(vertical_dagger, dict):
            raise ValueError("later DAgger rounds require H/V base-dataset lineage")
        lineage_fields = (
            "student_checkpoint_sha256",
            "horizontal_teacher_checkpoint_sha256",
            "vertical_teacher_checkpoint_sha256",
            "collector_seed",
            "round_index",
            "teacher_blend",
            "stride",
        )
        for field in lineage_fields:
            if horizontal_dagger.get(field) != vertical_dagger.get(field):
                raise ValueError(f"H/V base datasets disagree on DAgger lineage field {field}")
        if int(horizontal_dagger["round_index"]) != round_index - 1:
            raise ValueError("base datasets do not come from the immediately preceding DAgger round")
    return {
        "horizontal_dataset_sha256": expected_dataset_hashes["horizontal_dataset_sha256"],
        "vertical_dataset_sha256": expected_dataset_hashes["vertical_dataset_sha256"],
        "student_train_seed": int(distillation["train_seed"]),
        "student_split_seed": int(distillation["split_seed"]),
        "student_observation_ablation": distillation["observation_ablation"],
    }


class CheckpointActor:
    """Minimal deterministic RSL actor reader for feed-forward wall-brush checkpoints."""

    def __init__(self, checkpoint: str | Path, expected_observation_dim: int, device: torch.device):
        payload = _torch_load(checkpoint)
        state = payload.get("actor_state_dict", {})
        required = [
            "obs_normalizer._mean",
            "obs_normalizer._std",
            "mlp.0.weight",
            "mlp.0.bias",
            "mlp.2.weight",
            "mlp.2.bias",
            "mlp.4.weight",
            "mlp.4.bias",
            "mlp.6.weight",
            "mlp.6.bias",
        ]
        missing = [key for key in required if key not in state]
        if missing:
            raise ValueError(f"checkpoint {checkpoint} is missing actor keys: {missing}")
        if state["mlp.0.weight"].shape[1] != expected_observation_dim:
            raise ValueError(
                f"checkpoint {checkpoint} expects {state['mlp.0.weight'].shape[1]}D observations, "
                f"not {expected_observation_dim}D"
            )
        if state["mlp.6.weight"].shape[0] != ACTION_DIM:
            raise ValueError(f"checkpoint {checkpoint} action dimension is not {ACTION_DIM}")
        self.mean = state["obs_normalizer._mean"].to(device).reshape(1, -1)
        self.std = state["obs_normalizer._std"].to(device).reshape(1, -1).clamp_min(1.0e-6)
        self.layers = [
            (state[f"mlp.{index}.weight"].to(device), state[f"mlp.{index}.bias"].to(device))
            for index in (0, 2, 4, 6)
        ]

    def __call__(self, observation: torch.Tensor) -> torch.Tensor:
        value = (observation - self.mean) / (self.std + NORMALIZATION_EPS)
        for weight, bias in self.layers[:-1]:
            value = F.elu(F.linear(value, weight, bias))
        weight, bias = self.layers[-1]
        return F.linear(value, weight, bias)


def actor_observation_tensor(observations) -> torch.Tensor:
    if torch.is_tensor(observations):
        return observations
    try:
        value = observations["policy"]
    except (KeyError, TypeError, IndexError):
        value = observations["actor"]
    if not torch.is_tensor(value):
        raise ValueError(f"actor observation must be a tensor, got {type(value).__name__}")
    return value


def _as_torch(value):
    return value.torch if hasattr(value, "torch") else value


def reset_to_prior_ids(raw_env, num_envs: int) -> torch.Tensor:
    device = raw_env.device
    env_ids = torch.arange(num_envs, device=device)
    prior_ids = torch.arange(num_envs, device=device, dtype=torch.long)
    if num_envs != MIXED_MOTION_COUNT or int(raw_env.total_motions) != MIXED_MOTION_COUNT:
        raise ValueError(f"DAgger requires exactly {MIXED_MOTION_COUNT} environments and motions")
    raw_env.motion_ids[env_ids] = prior_ids
    raw_env.start_motion_times[env_ids] = 0.0
    raw_env.episode_length_buf[env_ids] = 0

    motion_res = raw_env.motion_lib.get_motion_state(prior_ids, torch.zeros(num_envs, device=device))
    asset: Articulation = raw_env.scene["robot"]
    joint_ids = torch.tensor([asset.joint_names.index(name) for name in JointNamesOrder], device=device)
    joint_pos = _as_torch(asset.data.default_joint_pos)[env_ids].clone()
    joint_vel = _as_torch(asset.data.default_joint_vel)[env_ids].clone()
    joint_pos[:, joint_ids] = motion_res["dof_pos"]
    asset.write_joint_state_to_sim(joint_pos, joint_vel, env_ids=env_ids)

    positions = motion_res["root_pos"] + raw_env.scene.env_origins[env_ids]
    velocities = torch.zeros((num_envs, 6), device=device)
    asset.write_root_pose_to_sim(torch.cat([positions, motion_res["root_rot"]], dim=-1), env_ids=env_ids)
    asset.write_root_velocity_to_sim(velocities, env_ids=env_ids)
    raw_env.scene.write_data_to_sim()
    raw_env.sim.forward()
    raw_env.scene.update(raw_env.step_dt)
    return prior_ids


def aggregate_teacher_dataset(
    base_path: str | Path,
    axis: str,
    observations: torch.Tensor,
    actions: torch.Tensor,
    prior_ids: torch.Tensor,
    steps: torch.Tensor,
    output_path: Path,
    provenance: dict,
) -> dict:
    base = _torch_load(base_path)
    validate_teacher_dataset_metadata(base.get("metadata", {}), expected_axis=axis)
    expected_command = torch.tensor([1.0, 0.0] if axis == "horizontal" else [0.0, 1.0])
    if observations.shape[1:] != (STUDENT_OBSERVATION_DIM,) or actions.shape[1:] != (ACTION_DIM,):
        raise ValueError(f"invalid {axis} DAgger tensor dimensions")
    if not torch.allclose(observations[:, -2:].cpu(), expected_command.expand(observations.shape[0], -1)):
        raise ValueError(f"{axis} DAgger observations contain the wrong command")

    base_metadata = dict(base["metadata"])
    round_index = int(provenance["round_index"])
    parent_dagger = validate_dagger_round_lineage(base_metadata, round_index, axis)
    dataset_provenance = {
        **provenance,
        "axis": axis,
        "base_dataset_path": str(Path(base_path).resolve()),
        "base_dataset_sha256": sha256_file(base_path),
    }
    dagger_history = list(base_metadata.get("dagger_history", []))
    payload = {
        "observations": torch.cat([base["observations"].cpu(), observations.cpu()]),
        "actions": torch.cat([base["actions"].cpu(), actions.cpu()]),
        "prior_ids": torch.cat([base["prior_ids"].cpu(), prior_ids.cpu()]),
        "steps": torch.cat([base["steps"].cpu(), steps.cpu()]),
        "metadata": base_metadata,
    }
    payload["metadata"].update(
        {
            "sample_count": int(payload["observations"].shape[0]),
            "base_sample_count": int(base["observations"].shape[0]),
            "dagger_sample_count": int(observations.shape[0]),
            "dagger": dataset_provenance,
            "parent_dagger": parent_dagger,
            "dagger_history": [*dagger_history, dataset_provenance],
        }
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, output_path)
    return payload["metadata"]


@hydra_task_config(args_cli.task, args_cli.agent)
def main(env_cfg: ManagerBasedRLEnvCfg | DirectRLEnvCfg | DirectMARLEnvCfg, agent_cfg: RslRlBaseRunnerCfg):
    if not 0.0 <= args_cli.teacher_blend <= 1.0:
        raise ValueError("teacher_blend must be in [0, 1]")
    if args_cli.stride <= 0:
        raise ValueError("stride must be positive")
    if args_cli.round_index <= 0:
        raise ValueError("round_index must be positive")
    student_distillation_lineage = validate_collection_lineage(
        args_cli.student_checkpoint,
        args_cli.base_horizontal_dataset,
        args_cli.base_vertical_dataset,
        args_cli.round_index,
    )
    agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.seed = args_cli.seed
    env_cfg.sim.device = args_cli.device
    if hasattr(env_cfg.observations, "policy"):
        env_cfg.observations.policy.enable_corruption = False

    env = gym.make(args_cli.task, cfg=env_cfg, render_mode=None)
    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    raw = env.unwrapped
    device = torch.device(raw.device)

    student_actor = CheckpointActor(args_cli.student_checkpoint, STUDENT_OBSERVATION_DIM, device)
    horizontal_teacher = CheckpointActor(
        args_cli.horizontal_teacher_checkpoint, TEACHER_OBSERVATION_DIM, device
    )
    vertical_teacher = CheckpointActor(args_cli.vertical_teacher_checkpoint, TEACHER_OBSERVATION_DIM, device)
    prior_ids = reset_to_prior_ids(raw, args_cli.num_envs)
    observations = actor_observation_tensor(env.get_observations())

    alive = torch.ones(args_cli.num_envs, dtype=torch.bool, device=device)
    done_steps = torch.full((args_cli.num_envs,), args_cli.num_steps, dtype=torch.int32, device=device)
    collected_observations = []
    collected_actions = []
    collected_prior_ids = []
    collected_steps = []
    squared_error_sum = 0.0
    correction_sample_count = 0

    with torch.inference_mode():
        for step in range(args_cli.num_steps):
            alive_before_step = alive.clone()
            if observations.shape != (args_cli.num_envs, STUDENT_OBSERVATION_DIM):
                raise ValueError(f"student observations must be [N, {STUDENT_OBSERVATION_DIM}]")
            student_actions = student_actor(observations)
            teacher_observations = observations[:, :TEACHER_OBSERVATION_DIM]
            horizontal_actions = horizontal_teacher(teacher_observations)
            vertical_actions = vertical_teacher(teacher_observations)
            vertical_mask = prior_ids >= HORIZONTAL_MOTION_COUNT
            teacher_actions = torch.where(vertical_mask.unsqueeze(1), vertical_actions, horizontal_actions)

            if step % args_cli.stride == 0:
                collected_observations.append(observations[alive_before_step].detach().cpu())
                collected_actions.append(teacher_actions[alive_before_step].detach().cpu())
                collected_prior_ids.append(prior_ids[alive_before_step].detach().cpu())
                collected_steps.append(
                    torch.full((int(alive_before_step.sum()),), step, dtype=torch.int32)
                )
            difference = (student_actions - teacher_actions).square().mean(dim=1)
            squared_error_sum += float(difference[alive_before_step].sum().item())
            correction_sample_count += int(alive_before_step.sum().item())
            actions = (1.0 - args_cli.teacher_blend) * student_actions + args_cli.teacher_blend * teacher_actions
            next_observations, _, dones, _ = env.step(actions)
            newly_done = dones.bool() & alive
            done_steps[newly_done] = step + 1
            alive &= ~dones.bool()
            observations = actor_observation_tensor(next_observations)
            if not torch.any(alive):
                break

    all_observations = torch.cat(collected_observations)
    all_actions = torch.cat(collected_actions)
    all_prior_ids = torch.cat(collected_prior_ids)
    all_steps = torch.cat(collected_steps)
    horizontal_mask = all_prior_ids < HORIZONTAL_MOTION_COUNT
    vertical_mask = ~horizontal_mask
    output_dir = Path(args_cli.output_dir)
    provenance = {
        "student_checkpoint": str(Path(args_cli.student_checkpoint).resolve()),
        "student_checkpoint_sha256": sha256_file(args_cli.student_checkpoint),
        "horizontal_teacher_checkpoint": str(Path(args_cli.horizontal_teacher_checkpoint).resolve()),
        "horizontal_teacher_checkpoint_sha256": sha256_file(args_cli.horizontal_teacher_checkpoint),
        "vertical_teacher_checkpoint": str(Path(args_cli.vertical_teacher_checkpoint).resolve()),
        "vertical_teacher_checkpoint_sha256": sha256_file(args_cli.vertical_teacher_checkpoint),
        "collector_seed": int(args_cli.seed),
        "round_index": int(args_cli.round_index),
        "teacher_blend": float(args_cli.teacher_blend),
        "stride": int(args_cli.stride),
        "student_distillation_lineage": student_distillation_lineage,
    }
    horizontal_metadata = aggregate_teacher_dataset(
        args_cli.base_horizontal_dataset,
        "horizontal",
        all_observations[horizontal_mask],
        all_actions[horizontal_mask],
        all_prior_ids[horizontal_mask],
        all_steps[horizontal_mask],
        output_dir / "horizontal_teacher.pt",
        provenance,
    )
    vertical_metadata = aggregate_teacher_dataset(
        args_cli.base_vertical_dataset,
        "vertical",
        all_observations[vertical_mask],
        all_actions[vertical_mask],
        all_prior_ids[vertical_mask],
        all_steps[vertical_mask],
        output_dir / "vertical_teacher.pt",
        provenance,
    )
    report = {
        **provenance,
        "task": args_cli.task,
        "num_envs": int(args_cli.num_envs),
        "num_steps": int(args_cli.num_steps),
        "survived_count": int((done_steps >= args_cli.num_steps).sum().item()),
        "mean_done_step": float(done_steps.float().mean().item()),
        "student_teacher_mse": squared_error_sum / max(1, correction_sample_count),
        "horizontal": horizontal_metadata,
        "vertical": vertical_metadata,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "dagger_report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
