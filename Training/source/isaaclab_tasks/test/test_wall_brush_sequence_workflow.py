import importlib.util
import os
import subprocess
import unittest
from pathlib import Path


TRAINING_ROOT = Path(__file__).resolve().parents[3]
WRAPPER = TRAINING_ROOT / "scripts" / "workstation_finetune_mixed_wall_brush_sequence_robust.sh"
SMOKE = (
    TRAINING_ROOT
    / "scripts"
    / "reinforcement_learning"
    / "rsl_rl"
    / "smoke_wall_brush_sequence_robust.py"
)
DOC = TRAINING_ROOT.parent / "docs" / "mixed_wall_brush_sequence_robust_v1.md"
TASK_ID = (
    "Isaac-Motion-Tracking-Mixed-Clean-Commanded-Wall-Brush-NoWallCollision-"
    "DreamControl-KimodoFingertip-SequenceRobust-v1"
)


def _load_smoke_module():
    spec = importlib.util.spec_from_file_location("smoke_wall_brush_sequence_robust", SMOKE)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


class WallBrushSequenceWorkflowTest(unittest.TestCase):
    def _dry_run_stage(self, stage: int) -> str:
        env = os.environ.copy()
        env.update(
            {
                "DRY_RUN": "1",
                "DREAMCONTROL_ROOT": str(TRAINING_ROOT.parent),
                "ISAACLAB_ROOT": "/tmp/isaaclab-sequence-workflow-test",
                "DREAMCONTROL_PYTHON": "/tmp/dreamcontrol-python",
            }
        )
        result = subprocess.run(
            ["bash", str(WRAPPER), str(stage), "32", "7", f"workflow_stage{stage}"],
            cwd=TRAINING_ROOT.parent,
            env=env,
            check=True,
            capture_output=True,
            text=True,
        )
        return result.stdout

    def test_wrapper_selects_one_curriculum_stage_and_keeps_resume_guards(self):
        expected_ranges = {
            1: (1, 1),
            2: (2, 2),
            3: (3, 3),
            4: (5, 6),
        }

        for stage, (minimum, maximum) in expected_ranges.items():
            with self.subTest(stage=stage):
                command = self._dry_run_stage(stage)
                self.assertIn(TASK_ID, command)
                self.assertIn("--checkpoint model_0.pt", command)
                self.assertIn("--reset_optimizer_on_resume", command)
                self.assertIn("--resume_action_std 0.003", command)
                self.assertIn("--no_init_at_random_ep_len", command)
                self.assertIn("--freeze_obs_normalization", command)
                self.assertIn(f"env.sequence_min_strokes={minimum}", command)
                self.assertIn(f"env.sequence_max_strokes={maximum}", command)
                self.assertIn("env.sequence_random_phase_reset_ratio=", command)
                self.assertIn("env.handoff_buffer_reset_ratio=", command)
                self.assertIn("env.observations.policy.enable_corruption=", command)
                self.assertNotIn("workstation_finetune_mixed_wall_brush_sequence_robust.sh 2", command)

    def test_wrapper_rejects_an_unknown_stage_without_launching_training(self):
        env = os.environ.copy()
        env["DRY_RUN"] = "1"
        result = subprocess.run(
            ["bash", str(WRAPPER), "5"],
            cwd=TRAINING_ROOT.parent,
            env=env,
            capture_output=True,
            text=True,
        )

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("stage must be one of 1, 2, 3, or 4", result.stderr)

    def test_smoke_report_summarizes_native_one_two_three_stroke_cases(self):
        smoke = _load_smoke_module()
        cases = [
            {
                "sequence_length": length,
                "observation_dim": 994,
                "action_dim": 27,
                "max_stroke_index": length - 1,
                "steps": length * 8,
                "early_done": False,
                "finite_observations": True,
                "finite_actions": True,
                "unique_motion_ids": True,
                "no_reset_between_intermediate_strokes": True,
            }
            for length in (1, 2, 3)
        ]

        report = smoke.build_report(
            task=TASK_ID,
            checkpoint="/tmp/model_0.pt",
            prior_file="/tmp/mixed.npz",
            cases=cases,
        )

        self.assertEqual(report["sequence_lengths"], [1, 2, 3])
        self.assertEqual(report["observation_dim"], 994)
        self.assertEqual(report["action_dim"], 27)
        self.assertEqual(report["max_stroke_index"], 2)
        self.assertEqual(report["steps"], 48)
        self.assertFalse(report["early_done"])
        self.assertTrue(report["finite_observations"])
        self.assertTrue(report["finite_actions"])
        self.assertTrue(report["unique_motion_ids"])
        self.assertTrue(report["no_reset_between_intermediate_strokes"])
        self.assertEqual(report["status"], "ok")

    def test_smoke_report_rejects_wrong_but_consistent_policy_dimensions(self):
        smoke = _load_smoke_module()
        for observation_dim, action_dim in ((993, 27), (994, 26)):
            with self.subTest(
                observation_dim=observation_dim,
                action_dim=action_dim,
            ):
                cases = [
                    {
                        "sequence_length": length,
                        "observation_dim": observation_dim,
                        "action_dim": action_dim,
                        "max_stroke_index": length - 1,
                        "steps": length * 8,
                        "early_done": False,
                        "finite_observations": True,
                        "finite_actions": True,
                        "no_reset_between_intermediate_strokes": True,
                    }
                    for length in (1, 2, 3)
                ]

                report = smoke.build_report(
                    task=TASK_ID,
                    checkpoint="/tmp/model_0.pt",
                    prior_file="/tmp/mixed.npz",
                    cases=cases,
                )

                self.assertEqual(report["observation_dim"], observation_dim)
                self.assertEqual(report["action_dim"], action_dim)
                self.assertEqual(report["status"], "failed")

    def test_smoke_extracts_actor_tensor_from_rsl_rl_observation_containers(self):
        smoke = _load_smoke_module()
        class FakeTensor:
            pass

        class FakeTorch:
            @staticmethod
            def is_tensor(value):
                return isinstance(value, FakeTensor)

        torch_module = FakeTorch()
        policy_observation = FakeTensor()

        self.assertIs(
            smoke.actor_observation_tensor(policy_observation, torch_module),
            policy_observation,
        )
        self.assertIs(
            smoke.actor_observation_tensor({"policy": policy_observation}, torch_module),
            policy_observation,
        )
        self.assertIs(
            smoke.actor_observation_tensor({"actor": policy_observation}, torch_module),
            policy_observation,
        )

        with self.assertRaisesRegex(ValueError, "cannot find actor observation tensor"):
            smoke.actor_observation_tensor({"critic": policy_observation}, torch_module)

    def test_smoke_rejects_duplicate_runtime_motion_ids(self):
        smoke = _load_smoke_module()
        cases = [
            {
                "sequence_length": length,
                "observation_dim": 994,
                "action_dim": 27,
                "max_stroke_index": length - 1,
                "steps": length * 8,
                "early_done": False,
                "finite_observations": True,
                "finite_actions": True,
                "unique_motion_ids": length != 2,
                "no_reset_between_intermediate_strokes": True,
            }
            for length in (1, 2, 3)
        ]

        report = smoke.build_report(
            task=TASK_ID,
            checkpoint="/tmp/model_0.pt",
            prior_file="/tmp/mixed.npz",
            cases=cases,
        )

        self.assertFalse(report["unique_motion_ids"])
        self.assertEqual(report["status"], "failed")

    def test_smoke_uses_task_native_sequence_state_not_old_evaluator_resets(self):
        source = SMOKE.read_text(encoding="utf-8")

        for snippet in [
            "raw.sequence_lengths",
            "raw.sequence_stroke_index",
            "env.step(actions)",
            '"no_reset_between_intermediate_strokes"',
        ]:
            self.assertIn(snippet, source)
        for forbidden in [
            "eval_wall_brush_policy_sequence",
            "_switch_prior_without_reset",
            "_reset_first_prior",
            "start_motion_times[:] = 0",
            "episode_length_buf[:] = 0",
        ]:
            self.assertNotIn(forbidden, source)

    def test_documentation_contains_bounded_smoke_and_manual_stage_commands(self):
        source = DOC.read_text(encoding="utf-8")

        self.assertIn(TASK_ID, source)
        self.assertIn("smoke_wall_brush_sequence_robust.py", source)
        self.assertIn("workstation_finetune_mixed_wall_brush_sequence_robust.sh 1", source)
        self.assertIn("workstation_finetune_mixed_wall_brush_sequence_robust.sh 4", source)
        self.assertIn("does not auto-chain", source)
        self.assertIn(
            "logs/rsl_rl/g1/mixed_clean_commanded_two_teacher_dagger_epsfixed_round1_20260710/model_0.pt",
            source,
        )
        self.assertNotIn(
            "--checkpoint checkpoints/wall_brush/mixed_clean_commanded_210/model_0.pt",
            source,
        )


if __name__ == "__main__":
    unittest.main()
