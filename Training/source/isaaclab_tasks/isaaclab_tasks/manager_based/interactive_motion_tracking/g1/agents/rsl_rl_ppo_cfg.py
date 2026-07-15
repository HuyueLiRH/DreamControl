# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlPpoActorCriticCfg, RslRlPpoAlgorithmCfg


@configclass
class G1RoughPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 24
    max_iterations = 3000
    save_interval = 50
    experiment_name = "g1_rough"
    empirical_normalization = True
    policy = RslRlPpoActorCriticCfg(
        init_noise_std=1.0,
        actor_hidden_dims=[512, 256, 128],
        critic_hidden_dims=[512, 256, 128],
        activation="elu",
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.008,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )


@configclass
class G1FlatPPORunnerCfg(G1RoughPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()

        self.max_iterations = 1500
        self.experiment_name = "g1"
        # self.policy.actor_hidden_dims = [256, 128, 128]
        # self.policy.critic_hidden_dims = [256, 128, 128]
        self.policy.actor_hidden_dims = [512, 256, 256]
        self.policy.critic_hidden_dims = [512, 256, 256]


@configclass
class G1WallBrushPPORunnerCfg(G1FlatPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()

        self.save_interval = 25
        self.algorithm.learning_rate = 1.0e-4
        self.algorithm.entropy_coef = 0.001
        self.algorithm.num_learning_epochs = 2
        self.algorithm.desired_kl = 0.004


@configclass
class G1WallBrushWarmstartPPORunnerCfg(G1WallBrushPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()

        self.policy.init_noise_std = 0.08
        self.algorithm.entropy_coef = 0.0001


@configclass
class G1WallBrushStabilityFineTunePPORunnerCfg(G1WallBrushWarmstartPPORunnerCfg):
    """Small trust-region updates for stability without erasing the distilled task policy."""

    def __post_init__(self):
        super().__post_init__()

        self.save_interval = 25
        self.policy.init_noise_std = 0.003
        self.algorithm.learning_rate = 2.0e-5
        self.algorithm.clip_param = 0.08
        self.algorithm.entropy_coef = 2.0e-5
        self.algorithm.num_learning_epochs = 2
        self.algorithm.desired_kl = 0.002


@configclass
class G1WallBrushSequenceRobustPPORunnerCfg(G1WallBrushStabilityFineTunePPORunnerCfg):
    """Conservative PPO updates for long-horizon no-reset wall-brush sequences."""

    def __post_init__(self):
        super().__post_init__()

        self.num_steps_per_env = 48
        self.max_iterations = 5000
        self.save_interval = 25


@configclass
class G1WallBrushStancePPORunnerCfg(G1FlatPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()

        self.save_interval = 10
        self.algorithm.learning_rate = 1.0e-4
        self.algorithm.entropy_coef = 0.002
        self.algorithm.num_learning_epochs = 2
        self.algorithm.desired_kl = 0.004
