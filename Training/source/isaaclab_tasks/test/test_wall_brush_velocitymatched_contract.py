import unittest
from pathlib import Path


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
BASE_TRAIN_WRAPPER = REPO_ROOT / "scripts" / "workstation_wall_brush_kimodo_antijitter_train.sh"
USD_PREP_SCRIPT = REPO_ROOT / "scripts" / "reinforcement_learning" / "rsl_rl" / "prepare_kimodo_g1skel34_clean_usd.py"
EVAL_SCRIPT = REPO_ROOT / "scripts" / "reinforcement_learning" / "rsl_rl" / "eval_wall_brush_policy_102prior.py"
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
