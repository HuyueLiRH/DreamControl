import hashlib
import json
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[3]
TASK_DIR = (
    REPO_ROOT
    / "source"
    / "isaaclab_tasks"
    / "isaaclab_tasks"
    / "manager_based"
    / "interactive_motion_tracking"
    / "g1"
)
VERTICAL_TASK_FILE = TASK_DIR / "motion_tracking_vertical_wall_brush_env.py"
REGISTRY_FILE = TASK_DIR / "__init__.py"
VERTICAL_TRAIN_WRAPPER = (
    REPO_ROOT / "scripts" / "workstation_vertical_wall_brush_kimodo_velocity_matched_fromscratch_train.sh"
)
CHECKPOINT_README = (
    REPO_ROOT / "checkpoints" / "wall_brush" / "velocitymatched_vertical108" / "README.md"
)
CHECKPOINT_FILE = CHECKPOINT_README.with_name("model_29998.pt")
EVAL_FILE = CHECKPOINT_README.with_name("vertical_onecolumn108_model29998_eval.json")
PIPELINE_DOC = REPO_ROOT.parent / "docs" / "vertical_wall_brush_velocitymatched_pipeline.md"


class VerticalWallBrushVelocityMatchedContractTest(unittest.TestCase):
    def test_vertical_task_and_wrapper_are_separate_from_horizontal(self):
        self.assertTrue(VERTICAL_TASK_FILE.exists())
        self.assertTrue(VERTICAL_TRAIN_WRAPPER.exists())
        vertical_source = VERTICAL_TASK_FILE.read_text(encoding="utf-8")
        wrapper_source = VERTICAL_TRAIN_WRAPPER.read_text(encoding="utf-8")

        for snippet in [
            "VERTICAL_WALL_BRUSH_PRIOR",
            "Wall_Brush_OneColumn_108_20260630",
            "wall_brush_one_column_108_prior_references_dreamcontrol_staged250_visual_source_v1.npz",
            "G1VerticalWallBrushDreamControlKimodoFingertipVelocityMatchedAntiJitterRewards",
            "G1VerticalWallBrushNoWallCollisionDreamControlKimodoFingertipVelocityMatchedAntiJitterEnvCfg",
            'self.wall_brush_stroke_axis = "vertical"',
            'self.wall_brush_stroke_direction = "bottom_to_top"',
        ]:
            self.assertIn(snippet, vertical_source)

        for snippet in [
            "Isaac-Motion-Tracking-Vertical-Wall-Brush-NoWallCollision-DreamControl-",
            'export WALL_BRUSH_PRIOR="$VERTICAL_WALL_BRUSH_PRIOR"',
            'bash "$SCRIPT_DIR/workstation_wall_brush_kimodo_antijitter_train.sh"',
            "vertical_wall_brush_onecolumn108_velocitymatched_fromscratch",
        ]:
            self.assertIn(snippet, wrapper_source)

    def test_vertical_task_is_registered(self):
        registry_source = REGISTRY_FILE.read_text(encoding="utf-8")
        self.assertIn(
            "Isaac-Motion-Tracking-Vertical-Wall-Brush-NoWallCollision-DreamControl-"
            "KimodoFingertipVelocityMatchedAntiJitter-v0",
            registry_source,
        )
        self.assertIn(
            "motion_tracking_vertical_wall_brush_env:"
            "G1VerticalWallBrushNoWallCollisionDreamControlKimodoFingertipVelocityMatchedAntiJitterEnvCfg",
            registry_source,
        )

    def test_success_artifacts_are_documented(self):
        self.assertTrue(CHECKPOINT_README.exists())
        self.assertTrue(PIPELINE_DOC.exists())
        readme = CHECKPOINT_README.read_text(encoding="utf-8")
        pipeline = PIPELINE_DOC.read_text(encoding="utf-8")

        for source in [readme, pipeline]:
            for snippet in [
                "model_29998.pt",
                "108/108",
                "107/108",
                "wall_brush_one_column_108_prior_references_dreamcontrol_staged250_visual_source_v1.npz",
            ]:
                self.assertIn(snippet, source)

    def test_checkpoint_and_eval_artifacts_match_the_published_result(self):
        self.assertTrue(CHECKPOINT_FILE.exists())
        self.assertGreater(CHECKPOINT_FILE.stat().st_size, 1_000_000)
        digest = hashlib.sha256(CHECKPOINT_FILE.read_bytes()).hexdigest()
        self.assertEqual(digest, "91f571e68457453a6d1cd78421ce036c544f59fb8ea40313c7f48a5bbbd55232")

        summary = json.loads(EVAL_FILE.read_text(encoding="utf-8"))["summary"]
        self.assertEqual(summary["dreamcontrol_style_success_count"], 108)
        self.assertEqual(summary["training_milestone_pass_count"], 108)
        self.assertEqual(summary["acceptance_target_pass_count"], 107)
        self.assertEqual(summary["survival_rate"], 1.0)
        for key in [
            "total_wall_contact_terminations",
            "total_self_collision_terminations",
            "total_torso_below_terminations",
            "total_torso_angle_terminations",
        ]:
            self.assertEqual(summary[key], 0)


if __name__ == "__main__":
    unittest.main()
