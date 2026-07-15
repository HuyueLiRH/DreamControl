import unittest
import ast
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
TASK_FILE = TASK_DIR / "motion_tracking_sequence_robust_wall_brush_env.py"
REGISTRY_FILE = TASK_DIR / "__init__.py"
AGENT_CFG_FILE = TASK_DIR / "agents" / "rsl_rl_ppo_cfg.py"
BASE_TASK_FILE = TASK_DIR / "motion_tracking_wall_brush_env.py"
TARGET_REF_FILE = (
    REPO_ROOT
    / "source"
    / "isaaclab_tasks"
    / "isaaclab_tasks"
    / "manager_based"
    / "motion_tracking"
    / "g1"
    / "motion_tracking_env.py"
)


class WallBrushSequenceRobustTaskTest(unittest.TestCase):
    def test_sequence_task_preserves_the_mixed_policy_interface(self):
        self.assertTrue(TASK_FILE.exists(), f"missing sequence task: {TASK_FILE}")
        task_source = TASK_FILE.read_text(encoding="utf-8")
        registry_source = REGISTRY_FILE.read_text(encoding="utf-8")
        agent_source = AGENT_CFG_FILE.read_text(encoding="utf-8")

        task_id = (
            "Isaac-Motion-Tracking-Mixed-Clean-Commanded-Wall-Brush-NoWallCollision-"
            "DreamControl-KimodoFingertip-SequenceRobust-v1"
        )
        self.assertIn(task_id, registry_source)
        self.assertIn("G1MixedCleanCommandedWallBrushSequenceRobustV1EnvCfg", task_source)
        self.assertIn("MixedCleanCommandedObservationsCfg", task_source)
        self.assertIn("sequence_target_ref", task_source)
        self.assertIn("sequence_current_time_enc", task_source)
        self.assertIn("G1WallBrushSequenceRobustPPORunnerCfg", agent_source)
        self.assertIn("self.episode_length_s = 60.0", task_source)

    def test_sequence_clock_is_defined_during_pre_runtime_observation_shape_checks(self):
        task_source = TASK_FILE.read_text(encoding="utf-8")

        self.assertIn('episode_steps = env.__dict__.get("episode_length_buf")', task_source)
        self.assertIn("if episode_steps is None:", task_source)
        self.assertIn("torch.zeros(env.scene.num_envs, device=env.device, dtype=torch.long)", task_source)

    def test_stroke_handoff_changes_reference_without_writing_physics_state(self):
        task_source = TASK_FILE.read_text(encoding="utf-8")
        base_source = BASE_TASK_FILE.read_text(encoding="utf-8")
        target_ref_source = TARGET_REF_FILE.read_text(encoding="utf-8")

        for snippet in [
            "def sequence_motion_state(",
            "def advance_sequence_reference(",
            "interval_range_s=(0.02, 0.02)",
            "def sequence_complete(",
            "time_out=True",
            "sequence_motion_ids",
            "sequence_stroke_index",
            "sequence_start_step",
        ]:
            self.assertIn(snippet, task_source)
        self.assertIn("wall_brush_sequence_motion_state", base_source)
        self.assertIn("wall_brush_sequence_motion_state", target_ref_source)

        tree = ast.parse(task_source)
        advance = next(
            node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "advance_sequence_reference"
        )
        advance_source = ast.get_source_segment(task_source, advance) or ""
        for forbidden in ["write_root", "write_joint", "reset_idx", "scene.reset"]:
            self.assertNotIn(forbidden, advance_source)

    def test_real_handoff_buffer_restores_physics_and_action_history(self):
        task_source = TASK_FILE.read_text(encoding="utf-8")
        registry_source = REGISTRY_FILE.read_text(encoding="utf-8")

        for snippet in [
            "class SequenceRobustWallBrushEnv(ManagerBasedRLEnv)",
            "def _capture_handoff_states(",
            "def _restore_handoff_states(",
            "handoff_buffer_capacity",
            "handoff_buffer_reset_ratio",
            "sequence_handoff_root_state",
            "sequence_handoff_joint_pos",
            "sequence_handoff_joint_vel",
            "sequence_handoff_action",
            "sequence_handoff_prev_action",
            "sequence_handoff_initial_root_pos",
            "sequence_handoff_initial_foot_xy",
            "sequence_position_offset",
            "torch.multinomial",
        ]:
            self.assertIn(snippet, task_source)
        self.assertIn('entry_point=f"{__name__}.motion_tracking_sequence_robust_wall_brush_env:SequenceRobustWallBrushEnv"', registry_source)

    def test_handoff_replay_preserves_every_articulation_joint(self):
        task_source = TASK_FILE.read_text(encoding="utf-8")

        self.assertIn("articulation_joint_count = int(asset.data.joint_pos.shape[1])", task_source)
        self.assertIn(
            "env.sequence_handoff_joint_pos = torch.zeros((capacity, articulation_joint_count)",
            task_source,
        )

    def test_handoff_replay_preserves_smoothness_and_sequence_origin_history(self):
        task_source = TASK_FILE.read_text(encoding="utf-8")

        for history_name in [
            "wall_brush_prev_tip_pos",
            "wall_brush_prev_tip_vel",
            "wall_brush_prev_tip_accel",
            "wall_brush_tip_history_count",
            "wall_brush_prev_action_delta",
            "wall_brush_action_delta_valid",
            "mixed_stability_prev_action_delta",
            "mixed_stability_action_delta_valid",
            "wall_brush_initial_base_to_wall_distance",
            "wall_brush_initial_hand_target_error",
        ]:
            self.assertIn(f"sequence_handoff_{history_name}", task_source)
        self.assertIn("reset_wall_brush_success_buffers(env, changed_ids)", task_source)

    def test_axis_command_previews_cross_family_handoffs_without_changing_obs_dim(self):
        task_source = TASK_FILE.read_text(encoding="utf-8")

        self.assertIn("def sequence_axis_command_obs(", task_source)
        self.assertIn("preview_duration_s: float = 0.4", task_source)
        self.assertIn("current_command * (1.0 - blend) + next_command * blend", task_source)
        self.assertIn("wall_brush_axis_command = ObsTerm(func=sequence_axis_command_obs)", task_source)

    def test_completion_rewards_require_stroke_success_and_no_fall(self):
        task_source = TASK_FILE.read_text(encoding="utf-8")

        self.assertIn("def _successful_completion_mask(", task_source)
        self.assertIn("wall_brush_countable_success", task_source)
        self.assertIn("reset_terminated", task_source)
        self.assertIn("boundary & _successful_completion_mask(env)", task_source)
        self.assertIn(
            "asset.write_joint_state_to_sim(restored_pos, restored_vel, env_ids=restore_ids)",
            task_source,
        )

    def test_late_sequence_rewards_target_accumulated_instability(self):
        task_source = TASK_FILE.read_text(encoding="utf-8")

        for snippet in [
            "G1MixedCleanCommandedWallBrushStabilityFineTuneRewards",
            "class G1MixedCleanCommandedWallBrushSequenceRobustRewards(",
            "def sequence_late_torso_tilt_l2(",
            "def sequence_cumulative_root_drift_l2(",
            "def sequence_cumulative_foot_displacement_l2(",
            "def sequence_handoff_action_jump_l2(",
            "def sequence_stroke_completion_bonus(",
            "def sequence_episode_completion_bonus(",
            "sequence_late_torso_tilt = RewTerm(",
            "sequence_cumulative_root_drift = RewTerm(",
            "sequence_cumulative_foot_displacement = RewTerm(",
            "sequence_handoff_action_jump = RewTerm(",
        ]:
            self.assertIn(snippet, task_source)

    def test_reset_distribution_includes_random_phase_and_real_handoffs(self):
        task_source = TASK_FILE.read_text(encoding="utf-8")
        target_ref_source = TARGET_REF_FILE.read_text(encoding="utf-8")

        for snippet in [
            "sequence_random_phase_reset_ratio",
            "sequence_random_phase_min_remaining_s",
            "random_phase_mask",
            "env.sequence_start_step[env_ids] = start_steps",
            "handoff_buffer_reset_ratio",
            "sequence_reset_in_progress",
        ]:
            self.assertIn(snippet, task_source)
        self.assertIn("def _resolve_motion_state(", target_ref_source)


if __name__ == "__main__":
    unittest.main()
