# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Script to train RL agent with RSL-RL."""

"""Launch Isaac Sim Simulator first."""

import argparse
import math
import sys

from isaaclab.app import AppLauncher

# local imports
import cli_args  # isort: skip


# add argparse arguments
parser = argparse.ArgumentParser(description="Train an RL agent with RSL-RL.")
parser.add_argument("--video", action="store_true", default=False, help="Record videos during training.")
parser.add_argument("--video_length", type=int, default=200, help="Length of the recorded video (in steps).")
parser.add_argument("--video_interval", type=int, default=2000, help="Interval between video recordings (in steps).")
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments to simulate.")
parser.add_argument("--task", type=str, default=None, help="Name of the task.")
parser.add_argument("--seed", type=int, default=None, help="Seed used for the environment")
parser.add_argument("--max_iterations", type=int, default=5000, help="RL Policy training iterations.")
parser.add_argument(
    "--no_init_at_random_ep_len",
    action="store_true",
    default=False,
    help="Start rollouts at episode phase zero instead of randomizing initial episode lengths.",
)
parser.add_argument(
    "--freeze_obs_normalization",
    action="store_true",
    default=False,
    help="Keep resumed actor/critic observation-normalization statistics fixed during training.",
)
parser.add_argument(
    "--reset_optimizer_on_resume",
    action="store_true",
    default=False,
    help="When resuming, load policy/value weights but start with a fresh optimizer and iteration counter.",
)
parser.add_argument(
    "--resume_action_std",
    type=float,
    default=None,
    help="If set, overwrite the resumed stochastic actor action standard deviation with this positive value.",
)
parser.add_argument(
    "--distributed", action="store_true", default=False, help="Run training with multiple GPUs or nodes."
)
# append RSL-RL cli arguments
cli_args.add_rsl_rl_args(parser)
# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()

# always enable cameras to record video
if args_cli.video:
    args_cli.enable_cameras = True

# clear out sys.argv for Hydra
sys.argv = [sys.argv[0]] + hydra_args

# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Check for minimum supported RSL-RL version."""

import importlib.metadata as metadata
import platform

from packaging import version

# for distributed training, check minimum supported rsl-rl version
RSL_RL_VERSION = "2.3.1"
installed_version = metadata.version("rsl-rl-lib")
if args_cli.distributed and version.parse(installed_version) < version.parse(RSL_RL_VERSION):
    if platform.system() == "Windows":
        cmd = [r".\isaaclab.bat", "-p", "-m", "pip", "install", f"rsl-rl-lib=={RSL_RL_VERSION}"]
    else:
        cmd = ["./isaaclab.sh", "-p", "-m", "pip", "install", f"rsl-rl-lib=={RSL_RL_VERSION}"]
    print(
        f"Please install the correct version of RSL-RL.\nExisting version is: '{installed_version}'"
        f" and required version is: '{RSL_RL_VERSION}'.\nTo install the correct version, run:"
        f"\n\n\t{' '.join(cmd)}\n"
    )
    exit(1)

"""Rest everything follows."""

import gymnasium as gym
import os
import torch
from datetime import datetime

from rsl_rl.runners import OnPolicyRunner

from isaaclab.envs import (
    DirectMARLEnv,
    DirectMARLEnvCfg,
    DirectRLEnvCfg,
    ManagerBasedRLEnvCfg,
    multi_agent_to_single_agent,
)
from isaaclab.utils.dict import print_dict
try:
    from isaaclab.utils.io import dump_pickle, dump_yaml
except ImportError:
    import pickle

    from isaaclab.utils.io import dump_yaml

    def dump_pickle(filename: str, data):
        with open(filename, "wb") as file:
            pickle.dump(data, file)

from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlVecEnvWrapper

import isaaclab_tasks  # noqa: F401
if args_cli.task and "Wall-Brush" in args_cli.task:
    import isaaclab_tasks.manager_based.interactive_motion_tracking.g1  # noqa: F401
from isaaclab_tasks.utils import get_checkpoint_path
from isaaclab_tasks.utils.hydra import hydra_task_config

# PLACEHOLDER: Extension template (do not remove this comment)

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.deterministic = False
torch.backends.cudnn.benchmark = False


def _upgrade_legacy_rsl_rl_cfg(train_cfg: dict) -> dict:
    """Adapt IsaacLab's deprecated policy cfg to rsl-rl >= 5 actor/critic cfg."""
    actor_cfg = train_cfg.get("actor")
    critic_cfg = train_cfg.get("critic")
    if actor_cfg and actor_cfg.get("class_name") and critic_cfg and critic_cfg.get("class_name"):
        return train_cfg

    policy_cfg = train_cfg.get("policy")
    if not policy_cfg:
        return train_cfg

    actor_hidden_dims = policy_cfg.get("actor_hidden_dims")
    critic_hidden_dims = policy_cfg.get("critic_hidden_dims")
    if not actor_hidden_dims or not critic_hidden_dims:
        return train_cfg

    obs_normalization = train_cfg.get("empirical_normalization", False)
    if isinstance(obs_normalization, dict):
        obs_normalization = True

    std_type = policy_cfg.get("noise_std_type", "scalar")
    distribution_class = (
        "HeteroscedasticGaussianDistribution"
        if policy_cfg.get("state_dependent_std", False)
        else "GaussianDistribution"
    )
    train_cfg["actor"] = {
        "class_name": "MLPModel",
        "hidden_dims": actor_hidden_dims,
        "activation": policy_cfg.get("activation", "elu"),
        "obs_normalization": bool(obs_normalization),
        "distribution_cfg": {
            "class_name": distribution_class,
            "init_std": policy_cfg.get("init_noise_std", 1.0),
            "std_type": std_type,
        },
    }
    train_cfg["critic"] = {
        "class_name": "MLPModel",
        "hidden_dims": critic_hidden_dims,
        "activation": policy_cfg.get("activation", "elu"),
        "obs_normalization": bool(obs_normalization),
        "distribution_cfg": None,
    }
    train_cfg.setdefault("obs_groups", {})

    algorithm_cfg = train_cfg.get("algorithm", {})
    algorithm_cfg.setdefault("optimizer", "adam")
    algorithm_cfg.setdefault("share_cnn_encoders", False)
    algorithm_cfg.setdefault("rnd_cfg", None)
    algorithm_cfg.setdefault("symmetry_cfg", None)
    train_cfg["algorithm"] = algorithm_cfg
    return train_cfg


def _set_actor_action_std(runner: OnPolicyRunner, action_std: float):
    if action_std <= 0.0:
        raise ValueError("--resume_action_std must be positive.")

    distribution = getattr(getattr(runner.alg, "actor", None), "distribution", None)
    if distribution is None:
        print("[WARN]: --resume_action_std was set, but the actor has no distribution to update.")
        return

    with torch.no_grad():
        if hasattr(distribution, "std_param"):
            distribution.std_param.data.fill_(action_std)
        elif hasattr(distribution, "log_std_param"):
            distribution.log_std_param.data.fill_(math.log(action_std))
        else:
            print("[WARN]: --resume_action_std was set, but no std parameter was found on the actor distribution.")
            return
    print(f"[INFO]: Resumed actor action std reset to {action_std}.")


def _freeze_observation_normalizers(runner: OnPolicyRunner):
    """Stop resumed normalizer statistics from drifting while retaining normalization."""
    frozen = []
    for model_name in ("actor", "critic"):
        model = getattr(runner.alg, model_name, None)
        normalizer = getattr(model, "obs_normalizer", None)
        count = getattr(normalizer, "count", None)
        if normalizer is None or count is None:
            continue
        frozen_count = int(count.item())
        normalizer.until = frozen_count
        frozen.append(f"{model_name}={frozen_count}")

    if not frozen:
        raise RuntimeError("--freeze_obs_normalization requested, but no observation normalizers were found.")
    print(f"[INFO]: Froze resumed observation normalizers at counts: {', '.join(frozen)}")


@hydra_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
def main(env_cfg: ManagerBasedRLEnvCfg | DirectRLEnvCfg | DirectMARLEnvCfg, agent_cfg: RslRlOnPolicyRunnerCfg):
    """Train with RSL-RL agent."""
    # override configurations with non-hydra CLI arguments
    agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
    env_cfg.scene.num_envs = args_cli.num_envs if args_cli.num_envs is not None else env_cfg.scene.num_envs
    agent_cfg.max_iterations = (
        args_cli.max_iterations if args_cli.max_iterations is not None else agent_cfg.max_iterations
    )

    # set the environment seed
    # note: certain randomizations occur in the environment initialization so we set the seed here
    env_cfg.seed = agent_cfg.seed
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device

    # multi-gpu training configuration
    if args_cli.distributed:
        env_cfg.sim.device = f"cuda:{app_launcher.local_rank}"
        agent_cfg.device = f"cuda:{app_launcher.local_rank}"

        # set seed to have diversity in different threads
        seed = agent_cfg.seed + app_launcher.local_rank
        env_cfg.seed = seed
        agent_cfg.seed = seed

    # specify directory for logging experiments
    log_root_path = os.path.join("logs", "rsl_rl", agent_cfg.experiment_name)
    log_root_path = os.path.abspath(log_root_path)
    print(f"[INFO] Logging experiment in directory: {log_root_path}")
    # specify directory for logging runs: {time-stamp}_{run_name}
    log_dir = datetime.now().strftime("%Y-%m-%d_%H-%M-%S") + "-" + str(args_cli.task)[22:-3]+"-a"
    # The Ray Tune workflow extracts experiment name using the logging line below, hence, do not change it (see PR #2346, comment-2819298849)
    print(f"Exact experiment name requested from command line: {log_dir}")
    if agent_cfg.run_name:
        log_dir += f"_{agent_cfg.run_name}"
    log_dir = os.path.join(log_root_path, log_dir)
    init_at_random_ep_len = not args_cli.no_init_at_random_ep_len
    print(f"[INFO]: RSL-RL init_at_random_ep_len={init_at_random_ep_len}")

    # create isaac environment
    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)

    # convert to single-agent instance if required by the RL algorithm
    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)

    # save resume path before creating a new log_dir
    if agent_cfg.resume or agent_cfg.algorithm.class_name == "Distillation":
        resume_path = get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)

    # wrap for video recording
    if args_cli.video:
        video_kwargs = {
            "video_folder": os.path.join(log_dir, "videos", "train"),
            "step_trigger": lambda step: step % args_cli.video_interval == 0,
            "video_length": args_cli.video_length,
            "disable_logger": True,
        }
        print("[INFO] Recording videos during training.")
        print_dict(video_kwargs, nesting=4)
        env = gym.wrappers.RecordVideo(env, **video_kwargs)

    # import pdb; pdb.set_trace()  # noqa: E702
    # wrap around environment for rsl-rl
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    # import pdb; pdb.set_trace()  # noqa: E702

    # create runner from rsl-rl
    runner_cfg = _upgrade_legacy_rsl_rl_cfg(agent_cfg.to_dict())
    runner = OnPolicyRunner(env, runner_cfg, log_dir=log_dir, device=agent_cfg.device)
    # import pdb; pdb.set_trace()  # noqa: E702
    # write git state to logs
    runner.add_git_repo_to_log(__file__)
    # load the checkpoint
    if agent_cfg.resume or agent_cfg.algorithm.class_name == "Distillation":
        print(f"[INFO]: Loading model checkpoint from: {resume_path}")
        # load previously trained model
        if args_cli.reset_optimizer_on_resume:
            runner.load(
                resume_path,
                load_cfg={
                    "actor": True,
                    "critic": True,
                    "optimizer": False,
                    "iteration": False,
                    "rnd": True,
                },
            )
            print("[INFO]: Loaded actor/critic weights only; optimizer and iteration counter were reset.")
        else:
            runner.load(resume_path)
        if args_cli.resume_action_std is not None:
            _set_actor_action_std(runner, args_cli.resume_action_std)
        if args_cli.freeze_obs_normalization:
            _freeze_observation_normalizers(runner)

    # dump the configuration into log-directory
    dump_yaml(os.path.join(log_dir, "params", "env.yaml"), env_cfg)
    dump_yaml(os.path.join(log_dir, "params", "agent.yaml"), agent_cfg)
    dump_pickle(os.path.join(log_dir, "params", "env.pkl"), env_cfg)
    dump_pickle(os.path.join(log_dir, "params", "agent.pkl"), agent_cfg)
    os.makedirs(os.path.join(log_dir, "params"), exist_ok=True)
    with open(os.path.join(log_dir, "params", "init_at_random_ep_len.txt"), "w", encoding="utf-8") as file:
        file.write(f"{init_at_random_ep_len}\n")
    with open(os.path.join(log_dir, "params", "freeze_obs_normalization.txt"), "w", encoding="utf-8") as file:
        file.write(f"{args_cli.freeze_obs_normalization}\n")
    # import pdb; pdb.set_trace()
    # run training
    runner.learn(num_learning_iterations=agent_cfg.max_iterations, init_at_random_ep_len=init_at_random_ep_len)

    # close the simulator
    env.close()


if __name__ == "__main__":
    # run the main function
    main()
    # close sim app
    simulation_app.close()
