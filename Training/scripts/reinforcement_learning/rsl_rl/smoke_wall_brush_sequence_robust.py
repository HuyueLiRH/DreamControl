#!/usr/bin/env python3
"""Run bounded checkpoint inference through the task-native sequence runtime."""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path
from typing import Any, Optional, Sequence


TASK_ID = (
    "Isaac-Motion-Tracking-Mixed-Clean-Commanded-Wall-Brush-NoWallCollision-"
    "DreamControl-KimodoFingertip-SequenceRobust-v1"
)
SEQUENCE_LENGTHS = (1, 2, 3)
EXPECTED_OBSERVATION_DIM = 994
EXPECTED_ACTION_DIM = 27
DEFAULT_PRIOR = (
    "/project/huyue/src/TrajGen/sample/Wall_Brush_Mixed_102H_108V_20260708/"
    "wall_brush_mixed_102h_108v_prior_references_dreamcontrol_staged250_visual_source_v1.npz"
)


def build_report(
    *,
    task: str,
    checkpoint: str,
    prior_file: str,
    cases: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Aggregate observable runtime results into the stable smoke JSON contract."""

    if not cases:
        raise ValueError("at least one smoke case is required")
    observation_dims = {int(case["observation_dim"]) for case in cases}
    action_dims = {int(case["action_dim"]) for case in cases}
    if len(observation_dims) != 1 or len(action_dims) != 1:
        raise ValueError("all smoke cases must use the same observation and action dimensions")

    sequence_lengths = [int(case["sequence_length"]) for case in cases]
    early_done = any(bool(case["early_done"]) for case in cases)
    finite_observations = all(bool(case["finite_observations"]) for case in cases)
    finite_actions = all(bool(case["finite_actions"]) for case in cases)
    unique_motion_ids = all(bool(case.get("unique_motion_ids", False)) for case in cases)
    no_intermediate_reset = all(
        bool(case["no_reset_between_intermediate_strokes"]) for case in cases
    )
    completed = all(bool(case.get("completed", True)) for case in cases)
    reached_every_stroke = all(
        int(case["max_stroke_index"]) >= int(case["sequence_length"]) - 1
        for case in cases
    )
    status_ok = (
        sequence_lengths == list(SEQUENCE_LENGTHS)
        and observation_dims == {EXPECTED_OBSERVATION_DIM}
        and action_dims == {EXPECTED_ACTION_DIM}
        and completed
        and reached_every_stroke
        and not early_done
        and finite_observations
        and finite_actions
        and unique_motion_ids
        and no_intermediate_reset
    )
    return {
        "schema_version": 1,
        "status": "ok" if status_ok else "failed",
        "runtime": "task_native_sequence",
        "task": task,
        "checkpoint": checkpoint,
        "prior_file": prior_file,
        "sequence_lengths": sequence_lengths,
        "observation_dim": observation_dims.pop(),
        "action_dim": action_dims.pop(),
        "max_stroke_index": max(int(case["max_stroke_index"]) for case in cases),
        "steps": sum(int(case["steps"]) for case in cases),
        "early_done": early_done,
        "finite_observations": finite_observations,
        "finite_actions": finite_actions,
        "unique_motion_ids": unique_motion_ids,
        "no_reset_between_intermediate_strokes": no_intermediate_reset,
        "cases": list(cases),
    }


def _policy_observations(env):
    result = env.get_observations()
    return result[0] if isinstance(result, tuple) else result


def actor_observation_tensor(observations, torch):
    """Return the actor tensor from legacy tensors or RSL-RL 5 TensorDicts."""

    if torch.is_tensor(observations):
        return observations
    for key in ("policy", "actor"):
        try:
            candidate = observations[key]
        except (KeyError, TypeError, IndexError):
            continue
        if torch.is_tensor(candidate):
            return candidate
        raise ValueError(
            f"{key} observation must be a tensor, got {type(candidate).__name__}"
        )
    raise ValueError(
        f"cannot find actor observation tensor in {type(observations).__name__}"
    )


def _run_case(env, policy, torch, sequence_length: int, steps_per_stroke: int, grace_steps: int):
    """Run one independently reset case; all intermediate transitions stay task-native."""

    env.reset()
    raw = env.unwrapped
    raw.sequence_lengths.fill_(sequence_length)
    active_motion_ids = raw.sequence_motion_ids[0, :sequence_length]
    unique_motion_ids = int(torch.unique(active_motion_ids).numel()) == sequence_length
    observation = _policy_observations(env)
    actor_observation = actor_observation_tensor(observation, torch)
    observation_dim = int(actor_observation.shape[-1])
    action_dim = int(raw.action_manager.total_action_dim)
    finite_observations = bool(torch.isfinite(actor_observation).all().item())
    finite_actions = True
    max_stroke_index = int(raw.sequence_stroke_index[0].item())
    expected_steps = sequence_length * steps_per_stroke
    previous_episode_age = int(raw.episode_length_buf[0].item())
    previous_stroke_index = max_stroke_index
    intermediate_reset_detected = False
    done = False
    early_done = False
    steps = 0

    for steps in range(1, expected_steps + grace_steps + 1):
        current_stroke_index = int(raw.sequence_stroke_index[0].item())
        max_stroke_index = max(max_stroke_index, current_stroke_index)
        actor_observation = actor_observation_tensor(observation, torch)
        finite_observations = finite_observations and bool(
            torch.isfinite(actor_observation).all().item()
        )
        with torch.inference_mode():
            actions = policy(observation)
        action_dim = int(actions.shape[-1])
        finite_actions = finite_actions and bool(torch.isfinite(actions).all().item())
        observation, _, dones, _ = env.step(actions)
        actor_observation = actor_observation_tensor(observation, torch)
        finite_observations = finite_observations and bool(
            torch.isfinite(actor_observation).all().item()
        )
        done = bool(dones[0].item())

        if done:
            early_done = steps < expected_steps or max_stroke_index < sequence_length - 1
            break

        episode_age = int(raw.episode_length_buf[0].item())
        stroke_index = int(raw.sequence_stroke_index[0].item())
        max_stroke_index = max(max_stroke_index, stroke_index)
        if episode_age < previous_episode_age or stroke_index < previous_stroke_index:
            intermediate_reset_detected = True
        previous_episode_age = episode_age
        previous_stroke_index = stroke_index

    no_intermediate_reset = not intermediate_reset_detected and not early_done
    return {
        "sequence_length": sequence_length,
        "observation_dim": observation_dim,
        "action_dim": action_dim,
        "max_stroke_index": max_stroke_index,
        "steps": steps,
        "expected_steps": expected_steps,
        "completed": done,
        "early_done": early_done,
        "finite_observations": finite_observations,
        "finite_actions": finite_actions,
        "unique_motion_ids": unique_motion_ids,
        "no_reset_between_intermediate_strokes": no_intermediate_reset,
        "intermediate_reset_count": int(intermediate_reset_detected),
    }


def _run_native(args_cli, simulation_app) -> dict[str, Any]:
    import importlib.metadata as metadata

    import gymnasium as gym
    import torch
    from rsl_rl.runners import OnPolicyRunner

    from isaaclab.envs import DirectMARLEnv, multi_agent_to_single_agent
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg

    import isaaclab_tasks  # noqa: F401
    import isaaclab_tasks.manager_based.interactive_motion_tracking.g1  # noqa: F401
    from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry

    import cli_args

    del simulation_app
    checkpoint = Path(args_cli.checkpoint).expanduser().resolve()
    prior_file = Path(args_cli.prior_file).expanduser().resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(f"checkpoint does not exist: {checkpoint}")
    if not prior_file.is_file():
        raise FileNotFoundError(f"prior file does not exist: {prior_file}")

    agent_cfg = cli_args.parse_rsl_rl_cfg(args_cli.task, args_cli)
    agent_cfg = handle_deprecated_rsl_rl_cfg(
        agent_cfg, metadata.version("rsl-rl-lib")
    )
    agent_cfg.device = args_cli.device
    env_cfg = load_cfg_from_registry(args_cli.task, "env_cfg_entry_point")
    env_cfg.scene.num_envs = 1
    env_cfg.seed = agent_cfg.seed
    env_cfg.sim.device = args_cli.device
    env_cfg.ref_motions_path = str(prior_file)
    env_cfg.wall_brush_stability_anchor_checkpoint = str(checkpoint)
    env_cfg.wall_brush_horizontal_motion_count = args_cli.horizontal_count
    env_cfg.sequence_min_strokes = min(SEQUENCE_LENGTHS)
    env_cfg.sequence_max_strokes = max(SEQUENCE_LENGTHS)
    env_cfg.sequence_random_phase_reset_ratio = 0.0
    env_cfg.handoff_buffer_reset_ratio = 0.0
    env_cfg.observations.policy.enable_corruption = False
    step_dt = float(env_cfg.sim.dt) * int(env_cfg.decimation)
    env_cfg.sequence_segment_duration_s = args_cli.steps_per_stroke * step_dt
    env_cfg.episode_length_s = (
        max(SEQUENCE_LENGTHS) * env_cfg.sequence_segment_duration_s + step_dt
    )
    env_cfg.log_dir = str(checkpoint.parent)

    env = gym.make(args_cli.task, cfg=env_cfg)
    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    if agent_cfg.class_name != "OnPolicyRunner":
        raise ValueError(f"unsupported runner class: {agent_cfg.class_name}")
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    runner.load(
        str(checkpoint),
        load_cfg={
            "actor": True,
            "critic": True,
            "optimizer": False,
            "iteration": False,
            "rnd": True,
        },
    )
    policy = runner.get_inference_policy(device=env.unwrapped.device)
    try:
        cases = [
            _run_case(
                env,
                policy,
                torch,
                sequence_length=length,
                steps_per_stroke=args_cli.steps_per_stroke,
                grace_steps=args_cli.grace_steps,
            )
            for length in SEQUENCE_LENGTHS
        ]
    finally:
        env.close()
        del runner

    return build_report(
        task=args_cli.task,
        checkpoint=str(checkpoint),
        prior_file=str(prior_file),
        cases=cases,
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    from isaaclab.app import AppLauncher

    import cli_args

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", default=TASK_ID)
    parser.add_argument("--prior_file", default=DEFAULT_PRIOR)
    parser.add_argument("--output", required=True)
    parser.add_argument("--steps_per_stroke", type=int, default=8)
    parser.add_argument("--grace_steps", type=int, default=2)
    parser.add_argument("--horizontal_count", type=int, default=102)
    parser.add_argument("--seed", type=int, default=7)
    cli_args.add_rsl_rl_args(parser)
    AppLauncher.add_app_launcher_args(parser)
    args_cli = parser.parse_args(argv)
    if not args_cli.checkpoint:
        parser.error("--checkpoint is required")
    if args_cli.steps_per_stroke < 2:
        parser.error("--steps_per_stroke must be at least 2")
    if args_cli.grace_steps < 0:
        parser.error("--grace_steps must be non-negative")
    app_launcher = AppLauncher(args_cli)
    simulation_app = app_launcher.app
    try:
        report = _run_native(args_cli, simulation_app)
        output = Path(args_cli.output).expanduser().resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report, indent=2))
        print(f"[INFO] Wrote {output}")
        return 0 if report["status"] == "ok" else 1
    except Exception:
        traceback.print_exc()
        sys.stderr.flush()
        raise
    finally:
        simulation_app.close()


if __name__ == "__main__":
    raise SystemExit(main())
