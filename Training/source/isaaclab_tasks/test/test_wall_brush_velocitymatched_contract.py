import unittest
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[3]
PROJECT_ROOT = REPO_ROOT.parent
TASK_FILE = (
    REPO_ROOT
    / "source"
    / "isaaclab_tasks"
    / "isaaclab_tasks"
    / "manager_based"
    / "interactive_motion_tracking"
    / "g1"
    / "motion_tracking_wall_brush_env.py"
)
VERTICAL_TASK_FILE = TASK_FILE.with_name("motion_tracking_vertical_wall_brush_env.py")
MIXED_TASK_FILE = TASK_FILE.with_name("motion_tracking_mixed_wall_brush_env.py")
REGISTRY_FILE = (
    REPO_ROOT
    / "source"
    / "isaaclab_tasks"
    / "isaaclab_tasks"
    / "manager_based"
    / "interactive_motion_tracking"
    / "g1"
    / "__init__.py"
)
TRAIN_WRAPPER = REPO_ROOT / "scripts" / "workstation_wall_brush_kimodo_velocity_matched_fromscratch_train.sh"
VERTICAL_TRAIN_WRAPPER = (
    REPO_ROOT / "scripts" / "workstation_vertical_wall_brush_kimodo_velocity_matched_fromscratch_train.sh"
)
MIXED_TRAIN_WRAPPER = (
    REPO_ROOT / "scripts" / "workstation_mixed_wall_brush_kimodo_velocity_matched_fromscratch_train.sh"
)
BASE_TRAIN_WRAPPER = REPO_ROOT / "scripts" / "workstation_wall_brush_kimodo_antijitter_train.sh"
USD_PREP_SCRIPT = REPO_ROOT / "scripts" / "reinforcement_learning" / "rsl_rl" / "prepare_kimodo_g1skel34_clean_usd.py"
EVAL_SCRIPT = REPO_ROOT / "scripts" / "reinforcement_learning" / "rsl_rl" / "eval_wall_brush_policy_102prior.py"
MIXED_PRIOR_BUILDER = REPO_ROOT / "scripts" / "tools" / "build_mixed_wall_brush_prior.py"
PIPELINE_DOC = PROJECT_ROOT / "docs" / "wall_brush_velocitymatched_pipeline.md"
CHECKPOINT_README = (
    PROJECT_ROOT / "Training" / "checkpoints" / "wall_brush" / "velocitymatched_accepted102" / "README.md"
)


class WallBrushVelocityMatchedContractTest(unittest.TestCase):
    def test_velocity_matched_task_is_registered(self):
        self.assertTrue(TASK_FILE.exists(), f"missing task file: {TASK_FILE}")
        self.assertTrue(REGISTRY_FILE.exists(), f"missing registry file: {REGISTRY_FILE}")
        task_source = TASK_FILE.read_text(encoding="utf-8")
        registry_source = REGISTRY_FILE.read_text(encoding="utf-8")

        for snippet in [
            "def _brush_tip_world_velocity(",
            "torch.cross(angular_vel, rotated_offset, dim=1)",
            "def brush_tip_velocity_reference_l2(",
            "def brush_tip_phase_velocity_l2(",
            "G1WallBrushDreamControlKimodoFingertipVelocityMatchedAntiJitterRewards",
            "G1WallBrushNoWallCollisionDreamControlKimodoFingertipVelocityMatchedAntiJitterEnvCfg",
            "brush_tip_velocity_reference = RewTerm(",
            "brush_tip_phase_velocity = RewTerm(",
            "KIMODO_BRUSH_TIP_LOCAL_OFFSET = (0.1733, 0.0075, 0.0102)",
            '"tip_mode": "link_local"',
            '"local_offset": KIMODO_BRUSH_TIP_LOCAL_OFFSET',
        ]:
            self.assertIn(snippet, task_source)

        task_id = (
            "Isaac-Motion-Tracking-Wall-Brush-NoWallCollision-DreamControl-"
            "KimodoFingertipVelocityMatchedAntiJitter-v0"
        )
        self.assertIn(task_id, registry_source)
        self.assertIn(
            "G1WallBrushNoWallCollisionDreamControlKimodoFingertipVelocityMatchedAntiJitterEnvCfg",
            registry_source,
        )

    def test_workstation_wrappers_pin_successful_route(self):
        self.assertTrue(TRAIN_WRAPPER.exists(), f"missing training wrapper: {TRAIN_WRAPPER}")
        self.assertTrue(BASE_TRAIN_WRAPPER.exists(), f"missing base wrapper: {BASE_TRAIN_WRAPPER}")
        source = TRAIN_WRAPPER.read_text(encoding="utf-8")
        base_source = BASE_TRAIN_WRAPPER.read_text(encoding="utf-8")

        for snippet in [
            "KimodoFingertipVelocityMatchedAntiJitter-v0",
            "Wall_Brush_102_Accepted_20260625",
            "wall_brush_102_prior_references_dreamcontrol_staged250_visual_source_v1.npz",
            'bash "$SCRIPT_DIR/workstation_wall_brush_kimodo_antijitter_train.sh"',
            '""',
            "accepted102_velocitymatched_fromscratch_8192env_20000iter_20260626",
        ]:
            self.assertIn(snippet, source)

        for snippet in [
            "workstation_wall_brush_env.sh",
            "prepare_kimodo_g1skel34_clean_usd.py",
            "KIMODO_G1SKEL34_SOURCE_USD",
            "KIMODO_G1SKEL34_CLEAN_USD",
            "export KIMODO_G1SKEL34_USD",
            "--resume_action_std",
            "--reset_optimizer_on_resume",
            'env.episode_length_s=10.0',
            'env.ref_motions_path="$WALL_BRUSH_PRIOR"',
        ]:
            self.assertIn(snippet, base_source)

    def test_vertical_wall_brush_has_separate_task_module_and_wrapper(self):
        self.assertTrue(VERTICAL_TASK_FILE.exists(), f"missing vertical task file: {VERTICAL_TASK_FILE}")
        self.assertTrue(VERTICAL_TRAIN_WRAPPER.exists(), f"missing vertical train wrapper: {VERTICAL_TRAIN_WRAPPER}")
        self.assertTrue(REGISTRY_FILE.exists(), f"missing registry file: {REGISTRY_FILE}")
        vertical_source = VERTICAL_TASK_FILE.read_text(encoding="utf-8")
        wrapper_source = VERTICAL_TRAIN_WRAPPER.read_text(encoding="utf-8")
        registry_source = REGISTRY_FILE.read_text(encoding="utf-8")

        task_id = (
            "Isaac-Motion-Tracking-Vertical-Wall-Brush-NoWallCollision-DreamControl-"
            "KimodoFingertipVelocityMatchedAntiJitter-v0"
        )
        prior_name = "wall_brush_one_column_108_prior_references_dreamcontrol_staged250_visual_source_v1.npz"

        for snippet in [
            "VERTICAL_WALL_BRUSH_PRIOR",
            "Wall_Brush_OneColumn_108_20260630",
            prior_name,
            "G1VerticalWallBrushDreamControlKimodoFingertipVelocityMatchedAntiJitterRewards",
            "G1VerticalWallBrushNoWallCollisionDreamControlKimodoFingertipVelocityMatchedAntiJitterEnvCfg",
            "G1WallBrushDreamControlKimodoFingertipVelocityMatchedAntiJitterRewards",
            "G1WallBrushNoWallCollisionDreamControlKimodoFingertipVelocityMatchedAntiJitterEnvCfg",
            'self.wall_brush_stroke_axis = "vertical"',
            'self.wall_brush_stroke_direction = "bottom_to_top"',
        ]:
            self.assertIn(snippet, vertical_source)

        for snippet in [
            task_id,
            "VERTICAL_WALL_BRUSH_PRIOR",
            prior_name,
            'export WALL_BRUSH_PRIOR="$VERTICAL_WALL_BRUSH_PRIOR"',
            'bash "$SCRIPT_DIR/workstation_wall_brush_kimodo_antijitter_train.sh"',
            "vertical_wall_brush_onecolumn108_velocitymatched_fromscratch",
        ]:
            self.assertIn(snippet, wrapper_source)
        self.assertNotIn('WALL_BRUSH_PRIOR="${WALL_BRUSH_PRIOR:-$VERTICAL_WALL_BRUSH_PRIOR}"', wrapper_source)

        self.assertIn(task_id, registry_source)
        self.assertIn(
            "motion_tracking_vertical_wall_brush_env:"
            "G1VerticalWallBrushNoWallCollisionDreamControlKimodoFingertipVelocityMatchedAntiJitterEnvCfg",
            registry_source,
        )

    def test_mixed_prior_builder_combines_horizontal_and_vertical_priors(self):
        self.assertTrue(MIXED_PRIOR_BUILDER.exists(), f"missing mixed prior builder: {MIXED_PRIOR_BUILDER}")
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            horizontal = tmp_path / "horizontal.npz"
            vertical = tmp_path / "vertical.npz"
            output = tmp_path / "mixed.npz"

            def _motion(prefix: float, count: int):
                return {
                    "dreamcontrol_root_pos": np.full((count, 250, 3), prefix, dtype=np.float32),
                    "dreamcontrol_root_rot": np.full((count, 250, 4), prefix + 0.1, dtype=np.float32),
                    "dreamcontrol_dof_pos": np.full((count, 250, 27), prefix + 0.2, dtype=np.float32),
                    "dreamcontrol_true_wall_points": np.full((count, 3, 3), prefix + 0.3, dtype=np.float32),
                    "constraint_frames": np.full((count, 3), 10, dtype=np.int64),
                    "motion_fps": np.array(25.0, dtype=np.float32),
                    "patch_param_names": np.array([f"source_{prefix}"]),
                }

            np.savez(horizontal, **_motion(1.0, 2))
            np.savez(vertical, **_motion(2.0, 3))

            result = subprocess.run(
                [
                    sys.executable,
                    str(MIXED_PRIOR_BUILDER),
                    "--horizontal",
                    str(horizontal),
                    "--vertical",
                    str(vertical),
                    "--output",
                    str(output),
                ],
                cwd=str(PROJECT_ROOT),
                check=False,
                text=True,
                capture_output=True,
            )
            self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
            mixed = np.load(output, allow_pickle=True)

            self.assertEqual(mixed["dreamcontrol_dof_pos"].shape, (5, 250, 27))
            np.testing.assert_array_equal(mixed["wall_brush_stroke_axis"], np.array([0, 0, 1, 1, 1], dtype=np.int64))
            self.assertEqual(int(mixed["horizontal_motion_count"]), 2)
            self.assertEqual(int(mixed["vertical_motion_count"]), 3)
            self.assertEqual(int(mixed["mixed_motion_count"]), 5)
            self.assertEqual(float(mixed["motion_fps"]), 25.0)
            np.testing.assert_array_equal(mixed["horizontal_patch_param_names"], np.array(["source_1.0"]))
            np.testing.assert_array_equal(mixed["vertical_patch_param_names"], np.array(["source_2.0"]))

    def test_mixed_wall_brush_has_separate_task_module_and_wrapper(self):
        self.assertTrue(MIXED_TASK_FILE.exists(), f"missing mixed task file: {MIXED_TASK_FILE}")
        self.assertTrue(MIXED_TRAIN_WRAPPER.exists(), f"missing mixed train wrapper: {MIXED_TRAIN_WRAPPER}")
        self.assertTrue(REGISTRY_FILE.exists(), f"missing registry file: {REGISTRY_FILE}")
        mixed_source = MIXED_TASK_FILE.read_text(encoding="utf-8")
        wrapper_source = MIXED_TRAIN_WRAPPER.read_text(encoding="utf-8")
        registry_source = REGISTRY_FILE.read_text(encoding="utf-8")

        task_id = (
            "Isaac-Motion-Tracking-Mixed-Wall-Brush-NoWallCollision-DreamControl-"
            "KimodoFingertipVelocityMatchedAntiJitter-v0"
        )
        prior_name = "wall_brush_mixed_102h_108v_prior_references_dreamcontrol_staged250_visual_source_v1.npz"

        for snippet in [
            "MIXED_WALL_BRUSH_PRIOR",
            "Wall_Brush_Mixed_102H_108V_20260708",
            prior_name,
            "G1MixedWallBrushDreamControlKimodoFingertipVelocityMatchedAntiJitterRewards",
            "G1MixedWallBrushNoWallCollisionDreamControlKimodoFingertipVelocityMatchedAntiJitterEnvCfg",
            "G1WallBrushDreamControlKimodoFingertipVelocityMatchedAntiJitterRewards",
            "G1WallBrushNoWallCollisionDreamControlKimodoFingertipVelocityMatchedAntiJitterEnvCfg",
            'self.wall_brush_stroke_axis = "mixed"',
            'self.wall_brush_expected_motion_count = 210',
        ]:
            self.assertIn(snippet, mixed_source)

        for snippet in [
            task_id,
            "MIXED_WALL_BRUSH_PRIOR",
            prior_name,
            'export WALL_BRUSH_PRIOR="$MIXED_WALL_BRUSH_PRIOR"',
            'bash "$SCRIPT_DIR/workstation_wall_brush_kimodo_antijitter_train.sh"',
            "mixed_wall_brush_102h108v_velocitymatched_fromscratch",
        ]:
            self.assertIn(snippet, wrapper_source)

        self.assertIn(task_id, registry_source)
        self.assertIn(
            "motion_tracking_mixed_wall_brush_env:"
            "G1MixedWallBrushNoWallCollisionDreamControlKimodoFingertipVelocityMatchedAntiJitterEnvCfg",
            registry_source,
        )

    def test_mixed_wall_brush_enables_random_phase_reset_and_training_perturbations(self):
        self.assertTrue(MIXED_TASK_FILE.exists(), f"missing mixed task file: {MIXED_TASK_FILE}")
        self.assertTrue(MIXED_TRAIN_WRAPPER.exists(), f"missing mixed train wrapper: {MIXED_TRAIN_WRAPPER}")
        mixed_source = MIXED_TASK_FILE.read_text(encoding="utf-8")
        wrapper_source = MIXED_TRAIN_WRAPPER.read_text(encoding="utf-8")

        for snippet in [
            "def reset_joints_for_mixed_wall_brush_random_phase(",
            "def reset_root_state_for_mixed_wall_brush_random_phase(",
            "env.random_phase_reset_enabled",
            "env.random_phase_min_remaining_s",
            "env.start_motion_times[env_ids] = _sample_mixed_wall_brush_start_times(",
            "class MixedWallBrushRandomizedEventCfg(",
            "reset_robot_joints = EventTerm(",
            "func=reset_joints_for_mixed_wall_brush_random_phase",
            "reset_base = EventTerm(",
            "func=reset_root_state_for_mixed_wall_brush_random_phase",
            "physics_material = EventTerm(",
            "static_friction_range",
            "base_external_force_torque = EventTerm(",
            "force_range",
            "push_robot = EventTerm(",
            "func=mdp.push_by_setting_velocity",
            "interval_range_s=(2.5, 4.5)",
            "self.random_phase_reset_enabled = True",
            "self.random_phase_min_remaining_s = 2.0",
            "self.reset_joint_position_noise_range = 0.015",
            "self.reset_root_xy_noise_range = 0.015",
            "self.reset_root_yaw_noise_range = 0.02",
            "self.sim.physx.enable_external_forces_every_iteration = True",
        ]:
            self.assertIn(snippet, mixed_source)

        for snippet in [
            'RANDOM_PHASE_RESET_ENABLED="${RANDOM_PHASE_RESET_ENABLED:-true}"',
            'RANDOM_PHASE_MIN_REMAINING_S="${RANDOM_PHASE_MIN_REMAINING_S:-2.0}"',
            'RESET_JOINT_POSITION_NOISE_RANGE="${RESET_JOINT_POSITION_NOISE_RANGE:-0.015}"',
            'RESET_ROOT_XY_NOISE_RANGE="${RESET_ROOT_XY_NOISE_RANGE:-0.015}"',
            'RESET_ROOT_YAW_NOISE_RANGE="${RESET_ROOT_YAW_NOISE_RANGE:-0.02}"',
            "env.random_phase_reset_enabled=\"$RANDOM_PHASE_RESET_ENABLED\"",
            "env.random_phase_min_remaining_s=\"$RANDOM_PHASE_MIN_REMAINING_S\"",
            "env.reset_joint_position_noise_range=\"$RESET_JOINT_POSITION_NOISE_RANGE\"",
            "env.reset_root_xy_noise_range=\"$RESET_ROOT_XY_NOISE_RANGE\"",
            "env.reset_root_yaw_noise_range=\"$RESET_ROOT_YAW_NOISE_RANGE\"",
        ]:
            self.assertIn(snippet, wrapper_source)

    def test_eval_and_usd_helpers_are_packaged(self):
        self.assertTrue(USD_PREP_SCRIPT.exists(), f"missing USD prep script: {USD_PREP_SCRIPT}")
        self.assertTrue(EVAL_SCRIPT.exists(), f"missing eval script: {EVAL_SCRIPT}")
        prep_source = USD_PREP_SCRIPT.read_text(encoding="utf-8")
        eval_source = EVAL_SCRIPT.read_text(encoding="utf-8")

        for snippet in [
            "g1_kimodo_g1skel34_robot_only_collision_attached.usd",
            "g1_kimodo_g1skel34_robot_only_collision_attached_single_articulation.usd",
            "UsdPhysics.ArticulationRootAPI",
            "PhysxSchema.PhysxArticulationAPI",
            "RemoveAPI",
            "Export(str(args_cli.output))",
        ]:
            self.assertIn(snippet, prep_source)

        for snippet in [
            "accepted 102 prior motions",
            'default=102',
            'default=500',
            "kimodo_local_fingertip",
            "mean_brush_tip_speed_mps",
            "max_brush_tip_jerk_mps3",
        ]:
            self.assertIn(snippet, eval_source)

    def test_pipeline_docs_record_the_eval_gate(self):
        self.assertTrue(PIPELINE_DOC.exists(), f"missing pipeline doc: {PIPELINE_DOC}")
        self.assertTrue(CHECKPOINT_README.exists(), f"missing checkpoint README: {CHECKPOINT_README}")
        source = PIPELINE_DOC.read_text(encoding="utf-8")
        readme = CHECKPOINT_README.read_text(encoding="utf-8")

        for snippet in [
            "DreamControl-style success: `102/102`",
            "Strict acceptance target pass: `88/102`",
            "Wall contact terminations: `0`",
            "Self-collision terminations: `0`",
            "model_19999.pt",
            "e017edd04524cd31c549347ca8de52a3c3c370a6368a60fa9eece3b4d0812404",
        ]:
            self.assertIn(snippet, source)

        for snippet in [
            "DreamControl-style success: `102/102`",
            "Strict target pass: `88/102`",
            "Illegal wall contact/self-collision/torso terminations: `0`",
        ]:
            self.assertIn(snippet, readme)


if __name__ == "__main__":
    unittest.main()
