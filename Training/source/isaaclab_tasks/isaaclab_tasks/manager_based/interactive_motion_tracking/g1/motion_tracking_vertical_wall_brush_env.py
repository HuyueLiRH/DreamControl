# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

from isaaclab.utils import configclass

from isaaclab_tasks.manager_based.interactive_motion_tracking.g1.motion_tracking_wall_brush_env import (
    G1WallBrushDreamControlKimodoFingertipVelocityMatchedAntiJitterRewards,
    G1WallBrushNoWallCollisionDreamControlKimodoFingertipVelocityMatchedAntiJitterEnvCfg,
)


VERTICAL_WALL_BRUSH_PRIOR = (
    "../TrajGen/sample/Wall_Brush_OneColumn_108_20260630/"
    "wall_brush_one_column_108_prior_references_dreamcontrol_staged250_visual_source_v1.npz"
)


@configclass
class G1VerticalWallBrushDreamControlKimodoFingertipVelocityMatchedAntiJitterRewards(
    G1WallBrushDreamControlKimodoFingertipVelocityMatchedAntiJitterRewards
):
    """Velocity-matched KIMODO fingertip rewards for the vertical one-column brush task."""


@configclass
class G1VerticalWallBrushNoWallCollisionDreamControlKimodoFingertipVelocityMatchedAntiJitterEnvCfg(
    G1WallBrushNoWallCollisionDreamControlKimodoFingertipVelocityMatchedAntiJitterEnvCfg
):
    """Full-body vertical wall-brush task using the reviewed one-column staged250 prior."""

    rewards: G1VerticalWallBrushDreamControlKimodoFingertipVelocityMatchedAntiJitterRewards = (
        G1VerticalWallBrushDreamControlKimodoFingertipVelocityMatchedAntiJitterRewards()
    )

    def __post_init__(self):
        super().__post_init__()
        self.ref_motions_path = VERTICAL_WALL_BRUSH_PRIOR
        self.wall_brush_stroke_axis = "vertical"
        self.wall_brush_stroke_direction = "bottom_to_top"
