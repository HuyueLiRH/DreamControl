import importlib.util
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[3]
CONTRACT_FILE = (
    REPO_ROOT
    / "scripts"
    / "reinforcement_learning"
    / "rsl_rl"
    / "wall_brush_distillation_contract.py"
)
TASK_DIR = (
    REPO_ROOT
    / "source"
    / "isaaclab_tasks"
    / "isaaclab_tasks"
    / "manager_based"
    / "interactive_motion_tracking"
    / "g1"
)
AGENT_CFG_FILE = TASK_DIR / "agents" / "rsl_rl_ppo_cfg.py"
MIXED_TASK_FILE = TASK_DIR / "motion_tracking_mixed_clean_commanded_wall_brush_env.py"
REGISTRY_FILE = TASK_DIR / "__init__.py"
EVAL_SCRIPT = REPO_ROOT / "scripts" / "reinforcement_learning" / "rsl_rl" / "eval_wall_brush_policy_102prior.py"
PLAY_SCRIPT = REPO_ROOT / "scripts" / "reinforcement_learning" / "rsl_rl" / "play_wall_brush_fixed_view.py"
TRAINER_SCRIPT = (
    REPO_ROOT
    / "scripts"
    / "reinforcement_learning"
    / "rsl_rl"
    / "train_wall_brush_distilled_student.py"
)
TRAIN_ENTRYPOINT = REPO_ROOT / "scripts" / "reinforcement_learning" / "rsl_rl" / "train.py"
COLLECT_WRAPPER = REPO_ROOT / "scripts" / "workstation_collect_wall_brush_distillation_teachers.sh"
DISTILL_WRAPPER = REPO_ROOT / "scripts" / "workstation_train_wall_brush_distilled_student.sh"
EVAL_WRAPPER = REPO_ROOT / "scripts" / "workstation_eval_mixed_clean_commanded_wall_brush.sh"
DAGGER_SCRIPT = REPO_ROOT / "scripts" / "reinforcement_learning" / "rsl_rl" / "collect_wall_brush_dagger.py"
DAGGER_WRAPPER = REPO_ROOT / "scripts" / "workstation_collect_wall_brush_dagger.sh"
STABILITY_WRAPPER = REPO_ROOT / "scripts" / "workstation_finetune_mixed_wall_brush_stability.sh"


def _load_contract():
    spec = importlib.util.spec_from_file_location("wall_brush_distillation_contract", CONTRACT_FILE)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


class MixedWallBrushDistillationTest(unittest.TestCase):
    def test_prior_ids_route_to_the_correct_teacher_and_command(self):
        contract = _load_contract()

        self.assertEqual(contract.teacher_axis_for_prior(0), "horizontal")
        self.assertEqual(contract.teacher_axis_for_prior(101), "horizontal")
        self.assertEqual(contract.teacher_axis_for_prior(102), "vertical")
        self.assertEqual(contract.teacher_axis_for_prior(209), "vertical")
        self.assertEqual(contract.axis_one_hot("horizontal"), (1.0, 0.0))
        self.assertEqual(contract.axis_one_hot("vertical"), (0.0, 1.0))
        self.assertEqual(contract.STUDENT_OBSERVATION_DIM, 994)
        self.assertEqual(contract.NORMALIZATION_EPS, 1.0e-2)

        with self.assertRaises(ValueError):
            contract.teacher_axis_for_prior(-1)
        with self.assertRaises(ValueError):
            contract.teacher_axis_for_prior(210)

    def test_clean_commanded_task_preserves_the_successful_physics_contract(self):
        self.assertTrue(MIXED_TASK_FILE.exists())
        task_source = MIXED_TASK_FILE.read_text(encoding="utf-8")
        registry_source = REGISTRY_FILE.read_text(encoding="utf-8")

        task_id = (
            "Isaac-Motion-Tracking-Mixed-Clean-Commanded-Wall-Brush-NoWallCollision-"
            "DreamControl-KimodoFingertipVelocityMatchedAntiJitter-v0"
        )
        for snippet in [
            "G1WallBrushNoWallCollisionDreamControlKimodoFingertipVelocityMatchedAntiJitterEnvCfg",
            "MixedCleanCommandedObservationsCfg",
            "wall_brush_axis_command_obs",
            'getattr(env, "motion_ids", None)',
            "wall_brush_axis_command = ObsTerm",
            "wall_brush_mixed_102h_108v_prior_references_dreamcontrol_staged250_visual_source_v1.npz",
            "self.wall_brush_horizontal_motion_count = HORIZONTAL_MOTION_COUNT",
        ]:
            self.assertIn(snippet, task_source)

        for forbidden in [
            "MixedWallBrushRandomizedEventCfg",
            "random_phase_reset_enabled",
            "enable_external_forces_every_iteration",
            "push_robot",
            "base_external_force_torque",
        ]:
            self.assertNotIn(forbidden, task_source)

        self.assertIn(task_id, registry_source)
        self.assertIn(
            "motion_tracking_mixed_clean_commanded_wall_brush_env:"
            "G1MixedCleanCommandedWallBrushEnvCfg",
            registry_source,
        )

    def test_teacher_samples_append_and_validate_the_axis_command(self):
        contract = _load_contract()
        teacher_observation = tuple(float(index) for index in range(contract.TEACHER_OBSERVATION_DIM))

        horizontal = contract.command_teacher_observation(teacher_observation, "horizontal")
        vertical = contract.command_teacher_observation(teacher_observation, "vertical")

        self.assertEqual(len(horizontal), contract.STUDENT_OBSERVATION_DIM)
        self.assertEqual(horizontal[-2:], (1.0, 0.0))
        self.assertEqual(vertical[-2:], (0.0, 1.0))
        with self.assertRaises(ValueError):
            contract.command_teacher_observation((0.0,), "horizontal")

        valid_metadata = {
            "axis": "vertical",
            "observation_dim": contract.STUDENT_OBSERVATION_DIM,
            "action_dim": contract.ACTION_DIM,
            "motion_count": contract.VERTICAL_MOTION_COUNT,
            "sample_count": 100,
        }
        contract.validate_teacher_dataset_metadata(valid_metadata, expected_axis="vertical")
        invalid_metadata = dict(valid_metadata, observation_dim=992)
        with self.assertRaises(ValueError):
            contract.validate_teacher_dataset_metadata(invalid_metadata, expected_axis="vertical")

    def test_eval_entrypoint_can_export_commanded_teacher_samples(self):
        source = EVAL_SCRIPT.read_text(encoding="utf-8")
        for snippet in [
            '"--distill_dataset_output"',
            '"--distill_axis"',
            '"--distill_stride"',
            "teacher_dataset_observations",
            "teacher_dataset_actions",
            "actor_observation_tensor",
            'observations["policy"]',
            '"observation_dim": STUDENT_OBSERVATION_DIM',
            '"action_dim": ACTION_DIM',
            "torch.save(teacher_dataset",
        ]:
            self.assertIn(snippet, source)

    def test_student_trainer_preserves_checkpoint_and_validation_contracts(self):
        self.assertTrue(TRAINER_SCRIPT.exists())
        source = TRAINER_SCRIPT.read_text(encoding="utf-8")
        for snippet in [
            "validate_teacher_dataset_metadata",
            "STUDENT_OBSERVATION_DIM",
            "ACTION_DIM",
            "split_by_prior_id",
            "adapt_normalized_first_layer",
            "NORMALIZATION_EPS",
            "new_std + NORMALIZATION_EPS",
            "set_normalizer_count",
            '"actor_state_dict"',
            '"critic_state_dict"',
            '"optimizer_state_dict": None',
            '"distillation"',
            '"validation_mse"',
            '"axis_validation_mse"',
        ]:
            self.assertIn(snippet, source)

    def test_workstation_pipeline_keeps_teachers_in_their_successful_tasks(self):
        for path in (COLLECT_WRAPPER, DISTILL_WRAPPER, EVAL_WRAPPER):
            self.assertTrue(path.exists(), path)
        collect_source = COLLECT_WRAPPER.read_text(encoding="utf-8")
        distill_source = DISTILL_WRAPPER.read_text(encoding="utf-8")
        eval_source = EVAL_WRAPPER.read_text(encoding="utf-8")

        self.assertIn("VelocityMatchedAntiJitter-v0", collect_source)
        self.assertIn("Vertical-Wall-Brush", collect_source)
        self.assertNotIn("Mixed-Wall-Brush", collect_source)
        self.assertIn("--distill_axis horizontal", collect_source)
        self.assertIn("--distill_axis vertical", collect_source)
        self.assertEqual(collect_source.count("--brush_link right_wrist_yaw_link"), 2)
        self.assertEqual(collect_source.count("--brush_tip_mode kimodo_local_fingertip"), 2)
        self.assertIn("train_wall_brush_distilled_student.py", distill_source)
        self.assertIn("Mixed-Clean-Commanded-Wall-Brush", eval_source)
        self.assertIn("--num_envs 210", eval_source)
        self.assertIn("--brush_link right_wrist_yaw_link", eval_source)
        self.assertIn("--brush_tip_mode kimodo_local_fingertip", eval_source)

    def test_eval_loads_inference_weights_without_an_optimizer(self):
        source = EVAL_SCRIPT.read_text(encoding="utf-8")
        self.assertIn("load_runner_for_inference", source)
        self.assertIn('"optimizer": False', source)

    def test_fixed_view_supports_distilled_checkpoint_and_kimodo_fingertip(self):
        source = PLAY_SCRIPT.read_text(encoding="utf-8")
        for snippet in [
            '"--brush_link"',
            '"--brush_tip_mode"',
            '"--brush_tip_local_offset"',
            "math_utils.quat_apply",
            '"optimizer": False',
            'env.metadata["render_fps"]',
        ]:
            self.assertIn(snippet, source)

    def test_dagger_collects_teacher_corrections_on_student_visited_states(self):
        self.assertTrue(DAGGER_SCRIPT.exists())
        self.assertTrue(DAGGER_WRAPPER.exists())
        source = DAGGER_SCRIPT.read_text(encoding="utf-8")
        wrapper = DAGGER_WRAPPER.read_text(encoding="utf-8")
        for snippet in [
            "CheckpointActor",
            "NORMALIZATION_EPS",
            "self.std + NORMALIZATION_EPS",
            "student_actor",
            "horizontal_teacher",
            "vertical_teacher",
            "teacher_blend",
            "alive_before_step",
            "aggregate_teacher_dataset",
            '"horizontal_teacher.pt"',
            '"vertical_teacher.pt"',
            '"student_teacher_mse"',
            "done_steps >= args_cli.num_steps",
        ]:
            self.assertIn(snippet, source)
        self.assertIn("Mixed-Clean-Commanded-Wall-Brush", wrapper)
        self.assertIn("--teacher_blend 0.25", wrapper)
        self.assertIn("--num_envs 210", wrapper)
        self.assertIn("mixed_clean_commanded_two_teacher_distilled_epsfixed_20260710", wrapper)

    def test_stability_finetune_is_an_isolated_commanded_task(self):
        task_source = MIXED_TASK_FILE.read_text(encoding="utf-8")
        registry_source = REGISTRY_FILE.read_text(encoding="utf-8")
        task_id = (
            "Isaac-Motion-Tracking-Mixed-Clean-Commanded-Wall-Brush-NoWallCollision-"
            "DreamControl-KimodoFingertipVelocityMatched-StabilityFineTune-v0"
        )

        for snippet in [
            "G1MixedCleanCommandedWallBrushStabilityFineTuneRewards",
            "G1MixedCleanCommandedWallBrushStabilityFineTuneEnvCfg",
            "checkpoint_action_anchor_l2",
            "grouped_action_rate_l2",
            "grouped_action_accel_l2",
            "base_roll_pitch_ang_vel_l2",
            "foot_slip_from_reset_penalty",
            "WallBrushKimodoNoRetreatEventCfg",
        ]:
            self.assertIn(snippet, task_source)
        self.assertIn(task_id, registry_source)
        self.assertTrue(STABILITY_WRAPPER.exists())

    def test_stability_finetune_uses_a_conservative_ppo_trust_region(self):
        agent_source = AGENT_CFG_FILE.read_text(encoding="utf-8")
        registry_source = REGISTRY_FILE.read_text(encoding="utf-8")
        wrapper_source = STABILITY_WRAPPER.read_text(encoding="utf-8")
        train_source = TRAIN_ENTRYPOINT.read_text(encoding="utf-8")

        for snippet in [
            "G1WallBrushStabilityFineTunePPORunnerCfg",
            "self.algorithm.learning_rate = 2.0e-5",
            "self.algorithm.clip_param = 0.08",
            "self.algorithm.desired_kl = 0.002",
            "self.policy.init_noise_std = 0.003",
        ]:
            self.assertIn(snippet, agent_source)
        stability_registration = registry_source.split(
            "Isaac-Motion-Tracking-Mixed-Clean-Commanded-Wall-Brush-NoWallCollision-"
            "DreamControl-KimodoFingertipVelocityMatched-StabilityFineTune-v0",
            1,
        )[1].split(")", 1)[0]
        self.assertIn("G1WallBrushStabilityFineTunePPORunnerCfg", stability_registration)
        self.assertIn("--reset_optimizer_on_resume", wrapper_source)
        self.assertIn("--resume_action_std 0.003", wrapper_source)
        self.assertIn("--no_init_at_random_ep_len", wrapper_source)
        self.assertIn("--freeze_obs_normalization", wrapper_source)
        self.assertIn('"--no_init_at_random_ep_len"', train_source)
        self.assertIn('"--freeze_obs_normalization"', train_source)
        self.assertIn("init_at_random_ep_len = not args_cli.no_init_at_random_ep_len", train_source)
        self.assertIn("_freeze_observation_normalizers(runner)", train_source)
        self.assertIn('"freeze_obs_normalization.txt"', train_source)
        self.assertIn("DREAMCONTROL_PYTHON", wrapper_source)
        self.assertNotIn("source /project/huyue/src/DreamControl/scripts/workstation_wall_brush_env.sh", wrapper_source)

    def test_eval_reports_temporal_whole_body_sway_metrics(self):
        source = EVAL_SCRIPT.read_text(encoding="utf-8")
        for snippet in [
            '"rms_root_roll_pitch_ang_vel_rps"',
            '"p95_root_roll_pitch_ang_vel_rps"',
            '"rms_base_lateral_speed_mps"',
            '"rms_lower_body_joint_vel_rps"',
            '"p95_lower_body_action_delta_l2"',
            '"p95_left_arm_action_delta_l2"',
            "root_ang_vel_b",
            "root_lin_vel_b",
        ]:
            self.assertIn(snippet, source)


if __name__ == "__main__":
    unittest.main()
