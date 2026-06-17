#!/usr/bin/env python3
"""Reset/step smoke for wall-brush Gym tasks."""

from __future__ import annotations

import argparse
import json
import traceback
from pathlib import Path
from typing import Any

from isaaclab.app import AppLauncher


DEFAULT_OUTPUT = "smoke_result.json"
DEFAULT_TASK = (
    "Isaac-Motion-Tracking-Wall-Brush-NoWallCollision-DreamControl-"
    "ButtonPressAlignedAntiJitter-G1InspireWholebodySmoke-v0"
)


parser = argparse.ArgumentParser(description="smoke_wall_brush_task_reset")
parser.add_argument("--task", type=str, default=DEFAULT_TASK)
parser.add_argument("--agent", type=str, default="rsl_rl_cfg_entry_point")
parser.add_argument("--num_envs", type=int, default=1)
parser.add_argument("--steps", type=int, default=20)
parser.add_argument("--output", type=Path, default=Path(DEFAULT_OUTPUT))
parser.add_argument("--ref_motions_path", type=str, default=None)
parser.add_argument("--strict", action="store_true")
AppLauncher.add_app_launcher_args(parser)
args_cli, _unknown_args = parser.parse_known_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym
import torch

import isaaclab_tasks  # noqa: F401
from isaaclab.envs import DirectMARLEnv, multi_agent_to_single_agent
from isaaclab_tasks.utils.parse_cfg import parse_env_cfg


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    return value


def _finite_tree(value: Any) -> bool:
    if isinstance(value, dict):
        return all(_finite_tree(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return all(_finite_tree(item) for item in value)
    if isinstance(value, torch.Tensor):
        if value.dtype == torch.bool:
            return True
        return bool(torch.isfinite(value).all().item())
    return True


def _zero_actions(raw_env) -> torch.Tensor:
    action_space = getattr(raw_env, "single_action_space", None)
    if action_space is None:
        action_space = getattr(raw_env, "action_space", None)
    if action_space is None or not hasattr(action_space, "shape"):
        raise RuntimeError(f"Could not resolve action space from env: {raw_env}")
    shape = tuple(action_space.shape)
    return torch.zeros((raw_env.num_envs, *shape), device=raw_env.device, dtype=torch.float32)


def _write_report(report: dict[str, object]) -> None:
    args_cli.output.parent.mkdir(parents=True, exist_ok=True)
    args_cli.output.write_text(json.dumps(_json_safe(report), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(_json_safe(report), indent=2, sort_keys=True), flush=True)


def main() -> None:
    report: dict[str, object] = {
        "status": "fail",
        "smoke": "smoke_wall_brush_task_reset",
        "task": args_cli.task,
        "num_envs": int(args_cli.num_envs),
        "steps_requested": int(args_cli.steps),
        "configuration_parse_ok": False,
        "unknown_args": list(_unknown_args),
    }
    env = None
    try:
        env_cfg = parse_env_cfg(
            args_cli.task,
            device=args_cli.device,
            num_envs=int(args_cli.num_envs),
            use_fabric=not bool(getattr(args_cli, "disable_fabric", False)),
        )
        report["configuration_parse_ok"] = True
        env_cfg.scene.env_spacing = 2.0
        if args_cli.ref_motions_path and hasattr(env_cfg, "ref_motions_path"):
            env_cfg.ref_motions_path = args_cli.ref_motions_path

        env = gym.make(args_cli.task, cfg=env_cfg, render_mode=None)
        if isinstance(env.unwrapped, DirectMARLEnv):
            env = multi_agent_to_single_agent(env)
        raw_env = env.unwrapped
        obs, _ = env.reset()
        obs_finite = _finite_tree(obs)
        action = _zero_actions(raw_env)
        reward_finite = True
        termination_finite = True
        truncation_finite = True
        finite_steps = 0
        last_reward = None
        last_terminated = None
        last_truncated = None

        with torch.inference_mode():
            for _ in range(max(0, int(args_cli.steps))):
                obs, reward, terminated, truncated, _ = env.step(action)
                step_ok = _finite_tree(obs) and _finite_tree(reward) and _finite_tree(terminated) and _finite_tree(truncated)
                if step_ok:
                    finite_steps += 1
                obs_finite = obs_finite and _finite_tree(obs)
                reward_finite = reward_finite and _finite_tree(reward)
                termination_finite = termination_finite and _finite_tree(terminated)
                truncation_finite = truncation_finite and _finite_tree(truncated)
                last_reward = reward
                last_terminated = terminated
                last_truncated = truncated

        robot_cfg = getattr(raw_env.cfg.scene, "robot", None)
        report.update(
            {
                "status": "ok"
                if obs_finite
                and reward_finite
                and termination_finite
                and truncation_finite
                and finite_steps == int(args_cli.steps)
                else "fail",
                "reset_ok": True,
                "obs_finite": bool(obs_finite),
                "reward_finite": bool(reward_finite),
                "termination_finite": bool(termination_finite),
                "truncation_finite": bool(truncation_finite),
                "finite_steps": int(finite_steps),
                "action_shape": list(action.shape),
                "last_reward": last_reward,
                "last_terminated": last_terminated,
                "last_truncated": last_truncated,
                "usd_path": str(getattr(getattr(robot_cfg, "spawn", None), "usd_path", "")),
                "fix_root_link": bool(getattr(getattr(getattr(robot_cfg, "spawn", None), "articulation_props", None), "fix_root_link", False)),
                "ref_motions_path": str(getattr(raw_env.cfg, "ref_motions_path", "")),
            }
        )
    except Exception as exc:
        report.update({"status": "fail", "error": repr(exc), "traceback": traceback.format_exc()})
    finally:
        if env is not None:
            env.close()

    _write_report(report)
    if args_cli.strict and report["status"] != "ok":
        raise SystemExit(1)


try:
    main()
finally:
    simulation_app.close()
