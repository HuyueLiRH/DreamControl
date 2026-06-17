import ast
import re
import tempfile
import unittest
from pathlib import Path


ARTIFACT_ROOT = Path(__file__).resolve().parent
SOURCE_ROOT = Path(__file__).resolve().parents[1]


def _find_repo_root(start: Path) -> Path:
    for candidate in (start, *start.parents):
        if (candidate / "scripts").exists() and (candidate / "rl_references").exists():
            return candidate
        if (
            (candidate / "scripts" / "reinforcement_learning" / "rsl_rl").exists()
            and (candidate / "source" / "isaaclab_tasks").exists()
        ):
            return candidate
        if (candidate / "Training").exists() and (candidate / "TrajGen").exists():
            return candidate
    return start


def _first_existing(*paths: Path) -> Path:
    for path in paths:
        try:
            exists = path.exists()
        except OSError:
            exists = False
        if exists:
            return path
    return paths[0]


LOCAL_REPO_ROOT = _find_repo_root(ARTIFACT_ROOT)
DREAMCONTROL_REPO_ROOT = LOCAL_REPO_ROOT.parent if LOCAL_REPO_ROOT.name == "Training" else LOCAL_REPO_ROOT
LOCAL_SCRIPTS_ROOT = _first_existing(LOCAL_REPO_ROOT / "Training" / "scripts", LOCAL_REPO_ROOT / "scripts")

TASK_SOURCE = _first_existing(
    SOURCE_ROOT
    / "isaaclab_tasks"
    / "manager_based"
    / "interactive_motion_tracking"
    / "g1"
    / "motion_tracking_wall_brush_env.py",
    ARTIFACT_ROOT / "motion_tracking_wall_brush_env.py",
)
INIT_SOURCE = _first_existing(
    SOURCE_ROOT / "isaaclab_tasks" / "manager_based" / "interactive_motion_tracking" / "g1" / "__init__.py",
    ARTIFACT_ROOT / "g1_init.py",
)
AGENT_SOURCE = _first_existing(INIT_SOURCE.parent / "agents" / "rsl_rl_ppo_cfg.py", ARTIFACT_ROOT / "rsl_rl_ppo_cfg.py")
TRAIN_WRAPPER = _first_existing(
    Path("/root/autodl-tmp/remote_dreamcontrol_wall_brush_staged_train.sh"),
    LOCAL_SCRIPTS_ROOT / "remote_dreamcontrol_wall_brush_staged_train.sh",
    ARTIFACT_ROOT / "remote_dreamcontrol_wall_brush_staged_train.sh",
)
EVAL_WRAPPER = _first_existing(
    Path("/root/autodl-tmp/remote_dreamcontrol_wall_brush_staged_eval.sh"),
    LOCAL_SCRIPTS_ROOT / "remote_dreamcontrol_wall_brush_staged_eval.sh",
    ARTIFACT_ROOT / "remote_dreamcontrol_wall_brush_staged_eval.sh",
)
BUTTONPRESS_TRAIN_WRAPPER = _first_existing(
    Path("/root/autodl-tmp/remote_wall_brush_buttonpress_aligned_train.sh"),
    LOCAL_SCRIPTS_ROOT / "remote_wall_brush_buttonpress_aligned_train.sh",
    ARTIFACT_ROOT / "remote_wall_brush_buttonpress_aligned_train.sh",
)
BUTTONPRESS_EVAL_WRAPPER = _first_existing(
    Path("/root/autodl-tmp/remote_wall_brush_buttonpress_aligned_eval.sh"),
    LOCAL_SCRIPTS_ROOT / "remote_wall_brush_buttonpress_aligned_eval.sh",
    ARTIFACT_ROOT / "remote_wall_brush_buttonpress_aligned_eval.sh",
)
BUTTONPRESS_SMOKE_WRAPPER = _first_existing(
    Path("/root/autodl-tmp/remote_wall_brush_buttonpress_aligned_smoke.sh"),
    LOCAL_SCRIPTS_ROOT / "remote_wall_brush_buttonpress_aligned_smoke.sh",
    ARTIFACT_ROOT / "remote_wall_brush_buttonpress_aligned_smoke.sh",
)
EVAL_SCRIPT = _first_existing(
    Path("/root/autodl-tmp/IsaacLab/scripts/reinforcement_learning/rsl_rl/eval_wall_brush_policy.py"),
    LOCAL_SCRIPTS_ROOT / "reinforcement_learning" / "rsl_rl" / "eval_wall_brush_policy.py",
    ARTIFACT_ROOT / "eval_wall_brush_policy.py",
)
PLAY_SCRIPT = _first_existing(
    Path("/root/autodl-tmp/IsaacLab/scripts/reinforcement_learning/rsl_rl/play_wall_brush_fixed_view.py"),
    LOCAL_SCRIPTS_ROOT / "reinforcement_learning" / "rsl_rl" / "play_wall_brush_fixed_view.py",
    ARTIFACT_ROOT / "play_wall_brush_fixed_view.py",
)
KINEMATIC_PLAY_SCRIPT = _first_existing(
    LOCAL_SCRIPTS_ROOT / "reinforcement_learning" / "rsl_rl" / "play_wall_brush_kinematic_prior.py",
    ARTIFACT_ROOT / "play_wall_brush_kinematic_prior.py",
)
OVERLAY_PLAY_SCRIPT = _first_existing(
    LOCAL_SCRIPTS_ROOT / "reinforcement_learning" / "rsl_rl" / "play_wall_brush_policy_vs_prior_overlay.py",
    ARTIFACT_ROOT / "play_wall_brush_policy_vs_prior_overlay.py",
)
OVERLAY_DEBUG_SCRIPT = _first_existing(
    LOCAL_SCRIPTS_ROOT / "reinforcement_learning" / "rsl_rl" / "debug_wall_brush_overlay_alignment.py",
    ARTIFACT_ROOT / "debug_wall_brush_overlay_alignment.py",
)
ASSET_CONTRACT_INSPECT_SCRIPT = _first_existing(
    LOCAL_SCRIPTS_ROOT / "reinforcement_learning" / "rsl_rl" / "inspect_wall_brush_asset_contract.py",
    ARTIFACT_ROOT / "inspect_wall_brush_asset_contract.py",
)
ISAAC_ASSET_FK_VALIDATE_SCRIPT = _first_existing(
    LOCAL_SCRIPTS_ROOT / "reinforcement_learning" / "rsl_rl" / "validate_wall_brush_isaac_asset_fk.py",
    ARTIFACT_ROOT / "validate_wall_brush_isaac_asset_fk.py",
)
WORKSTATION_ENV_SCRIPT = _first_existing(
    DREAMCONTROL_REPO_ROOT / "scripts" / "workstation_wall_brush_env.sh",
    ARTIFACT_ROOT / "workstation_wall_brush_env.sh",
)
CLASS_NAME = "G1WallBrushNoWallCollisionDreamControlEnvCfg"
TASK_ID = "Isaac-Motion-Tracking-Wall-Brush-NoWallCollision-DreamControl-v0"
WARMSTART_TASK_ID = "Isaac-Motion-Tracking-Wall-Brush-NoWallCollision-DreamControl-Warmstart-v0"
BALANCE_WARMSTART_TASK_ID = "Isaac-Motion-Tracking-Wall-Brush-NoWallCollision-DreamControl-BalanceWarmstart-v0"
BUTTONPRESS_BALANCE_TASK_ID = (
    "Isaac-Motion-Tracking-Wall-Brush-NoWallCollision-DreamControl-ButtonPressBalance-v0"
)
BUTTONPRESS_ALIGNED_TASK_ID = (
    "Isaac-Motion-Tracking-Wall-Brush-NoWallCollision-DreamControl-ButtonPressAligned-v0"
)
BUTTONPRESS_ALIGNED_ANTIJITTER_TASK_ID = (
    "Isaac-Motion-Tracking-Wall-Brush-NoWallCollision-DreamControl-ButtonPressAlignedAntiJitter-v0"
)
BUTTONPRESS_ANTIJITTER_TRAIN_WRAPPER = _first_existing(
    LOCAL_SCRIPTS_ROOT / "remote_wall_brush_buttonpress_aligned_antijitter_train.sh",
    ARTIFACT_ROOT / "remote_wall_brush_buttonpress_aligned_antijitter_train.sh",
)
BUTTONPRESS_ANTIJITTER_EVAL_WRAPPER = _first_existing(
    LOCAL_SCRIPTS_ROOT / "remote_wall_brush_buttonpress_aligned_antijitter_eval.sh",
    ARTIFACT_ROOT / "remote_wall_brush_buttonpress_aligned_antijitter_eval.sh",
)
BUTTONPRESS_ANTIJITTER_SWEEP_WRAPPER = _first_existing(
    LOCAL_SCRIPTS_ROOT / "remote_wall_brush_antijitter_sweep.sh",
    ARTIFACT_ROOT / "remote_wall_brush_antijitter_sweep.sh",
)
STANDSTILL_ROW_CONTACT_TASK_ID = (
    "Isaac-Motion-Tracking-Wall-Brush-NoWallCollision-DreamControl-StandStillRowContact-v0"
)
AGILE_BASE_CLASS_NAME = "G1WallBrushNoWallCollisionDreamControlAgileBaseEnvCfg"
AGILE_BASE_TASK_ID = "Isaac-Motion-Tracking-Wall-Brush-NoWallCollision-DreamControl-AgileBase-v0"
FALCON_RESIDUAL8D_CLASS_NAME = "G1WallBrushNoWallCollisionDreamControlFalconResidual8DEnvCfg"
FALCON_RESIDUAL8D_REWARDS_CLASS_NAME = "G1WallBrushDreamControlFalconResidual8DRewards"
FALCON_RESIDUAL8D_TASK_ID = (
    "Isaac-Motion-Tracking-Wall-Brush-NoWallCollision-DreamControl-FalconResidual8D-v0"
)
FALCON_RESIDUAL8D_TRAIN_WRAPPER = _first_existing(
    LOCAL_SCRIPTS_ROOT / "remote_wall_brush_falcon_residual8d_train.sh",
    ARTIFACT_ROOT / "remote_wall_brush_falcon_residual8d_train.sh",
)
FALCON_RESIDUAL8D_EVAL_WRAPPER = _first_existing(
    LOCAL_SCRIPTS_ROOT / "remote_wall_brush_falcon_residual8d_eval.sh",
    ARTIFACT_ROOT / "remote_wall_brush_falcon_residual8d_eval.sh",
)
FALCON_RESIDUAL8D_SMOKE_WRAPPER = _first_existing(
    LOCAL_SCRIPTS_ROOT / "remote_wall_brush_falcon_residual8d_smoke.sh",
    ARTIFACT_ROOT / "remote_wall_brush_falcon_residual8d_smoke.sh",
)
FALCON_RESIDUAL8D_JOINTS = [
    "waist_yaw_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
]
FORBIDDEN_TASK_ID = "Isaac-Motion-Tracking-Wall-Brush-NoWallCollision-StandPrepIK-UpperBodyResidualAnchor-v0"
STAGED250_REF = (
    "../TrajGen/sample/Wall_Brush_27/"
    "wall_brush_27_prior_references_dreamcontrol_staged250_standprefix_approach_stroke_recover.npz"
)
VISUAL_SOURCE_REF = "wall_brush_27_prior_references_dreamcontrol_staged250_visual_source_v1.npz"
AGILE_TEACHER_POLICY_DEFAULT_ROOT = "/root/autodl-tmp/WBC-AGILE/agile/data/policy/velocity_height_g1/"
AGILE_TEACHER_POLICY_DEFAULT_FILE = "unitree_g1_velocity_height_teacher.pt"
AGILE_TEACHER_POLICY_ENV = "AGILE_TEACHER_POLICY_PATH"
BRUSH_MOUNT_LINK = "right_hand_middle_0_link"
LEGACY_FINGERTIP_BRUSH_LINK = "right_hand_index_1_link"
WRIST_BRUSH_LINK = "right_wrist_yaw_link"


def _source() -> str:
    return TASK_SOURCE.read_text(encoding="utf-8")


def _class_block(source: str, name: str) -> str:
    match = re.search(rf"^class {name}(?:\([^)]+\))?:\n", source, flags=re.MULTILINE)
    if not match:
        raise AssertionError(f"{name} is not defined")
    next_match = re.search(
        r"^(?:@\w+(?:\([^)]*\))?\n)*class \w+(?:\([^)]+\))?:\n",
        source[match.end() :],
        flags=re.MULTILINE,
    )
    end = match.end() + next_match.start() if next_match else len(source)
    return source[match.start() : end]


def _function_block(source: str, name: str) -> str:
    signature_pattern = rf"^def {name}\([^)]*\)(?:\s*->\s*[^:]+)?:\n"
    match = re.search(signature_pattern, source, flags=re.MULTILINE)
    if not match:
        raise AssertionError(f"{name} is not defined")
    next_match = re.search(r"^def \w+\([^)]*\)(?:\s*->\s*[^:]+)?:\n", source[match.end() :], flags=re.MULTILINE)
    end = match.end() + next_match.start() if next_match else len(source)
    return source[match.start() : end]


def _literal_assignments(source: str) -> dict[str, object]:
    tree = ast.parse(source)
    body = tree.body[0].body if len(tree.body) == 1 and isinstance(tree.body[0], ast.ClassDef) else tree.body
    values: dict[str, object] = {}

    def resolve(node: ast.AST):
        if isinstance(node, ast.List):
            items = []
            for item in node.elts:
                if isinstance(item, ast.Starred) and isinstance(item.value, ast.Name):
                    items.extend(values[item.value.id])
                else:
                    items.append(resolve(item))
            return items
        if isinstance(node, ast.Tuple):
            return tuple(resolve(item) for item in node.elts)
        return ast.literal_eval(node)

    for node in body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            try:
                values[node.targets[0].id] = resolve(node.value)
            except (ValueError, TypeError, KeyError):
                pass
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            try:
                values[node.target.id] = resolve(node.value)
            except (ValueError, TypeError, KeyError):
                pass
    return values


class WallBrushFullBodyContractTest(unittest.TestCase):
    def test_find_repo_root_recognizes_remote_isaaclab_layout(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir) / "IsaacLab"
            test_dir = root / "source" / "isaaclab_tasks" / "test"
            test_dir.mkdir(parents=True)
            (root / "scripts" / "reinforcement_learning" / "rsl_rl").mkdir(parents=True)

            self.assertEqual(_find_repo_root(test_dir), root)

    def test_full_body_task_class_is_unlocked_27dof_and_uses_staged250_prior(self):
        block = _class_block(_source(), CLASS_NAME)
        normalized_block = block.replace('"\n            "', "")

        self.assertIn(f"class {CLASS_NAME}(G1WallBrushNoWallCollisionEnvCfg):", block)
        self.assertIn("actions: ActionsCfg = ActionsCfg()", block)
        self.assertIn(STAGED250_REF, normalized_block)
        self.assertIn("G1_MINIMAL_CFG.replace", block)
        self.assertIn("fix_root_link = False", block)
        self.assertNotIn("G1_MINIMAL_CFG_FIXED_BASE", block)
        self.assertNotIn("JointNamesOrder_UB", block)
        self.assertNotIn("WallBrushUpperBody", block)

    def test_full_body_task_uses_10s_50hz_virtual_wall_contract(self):
        block = _class_block(_source(), CLASS_NAME)

        self.assertIn("self.decimation = 4", block)
        self.assertIn("self.episode_length_s = 10.0", block)
        self.assertIn("self.sim.dt = 0.005", block)
        self.assertIn("G1WallBrushNoWallCollisionEnvCfg", block)
        self.assertIn("terminations: WallBrushDreamControlTerminationsCfg", block)

    def test_asset_contract_inspector_checks_real_hand_usd_and_brush_link(self):
        script_source = ASSET_CONTRACT_INSPECT_SCRIPT.read_text(encoding="utf-8")

        self.assertIn("HumanoidVerse/humanoidverse/data/robots/g1/g1_27dof_with_hands_min_collisions_flat_white.usd", script_source)
        self.assertIn("g1_27dof_with_hands_min_collisions_flat_white.usd", script_source)
        self.assertIn("expected_usd_path_suffix", script_source)
        self.assertIn("usd_path_matches_expected", script_source)
        self.assertIn("BRUSH_LINK", script_source)
        self.assertIn("right_hand_middle_0_link", script_source)
        self.assertIn("required_links_missing", script_source)
        self.assertIn("body_names_contains_gripper", script_source)
        self.assertIn("hand_masses", script_source)
        self.assertIn("hand_default_joint_pos", script_source)
        self.assertIn("collision_counts", script_source)
        self.assertIn("enabled_self_collisions", script_source)
        self.assertIn("json.dumps", script_source)

    def test_isaac_asset_fk_validator_uses_loaded_hand_asset_not_urdf_only(self):
        script_source = ISAAC_ASSET_FK_VALIDATE_SCRIPT.read_text(encoding="utf-8")

        self.assertIn("HumanoidVerse/humanoidverse/data/robots/g1/g1_27dof_with_hands_min_collisions_flat_white.usd", script_source)
        self.assertIn("expected_usd_path_suffix", script_source)
        self.assertIn("--expected_usd_path_suffix", script_source)
        self.assertIn("args_cli.expected_usd_path_suffix", script_source)
        self.assertIn("usd_path_matches_expected", script_source)
        self.assertIn("right_hand_index_1_link", script_source)
        self.assertIn("body_link_state_w", script_source)
        self.assertIn("write_joint_state_to_sim", script_source)
        self.assertIn("write_root_pose_to_sim", script_source)
        self.assertIn("dreamcontrol_dof_pos", script_source)
        self.assertIn("visual_brush_tip_ref", script_source)
        self.assertIn("kimodo_to_dreamcontrol_matrix", script_source)
        self.assertIn("source_contract_failures", script_source)
        self.assertNotIn("pytorch_kinematics", script_source)

    def test_isaac_asset_fk_validator_can_sweep_candidate_hand_links(self):
        script_source = ISAAC_ASSET_FK_VALIDATE_SCRIPT.read_text(encoding="utf-8")

        self.assertIn("--candidate_body_links", script_source)
        self.assertIn("--tip_offset_source", script_source)
        self.assertIn("candidate_body_link_summaries", script_source)
        self.assertIn("best_body_link", script_source)
        self.assertIn("dreamcontrol_brush_offset", script_source)
        self.assertIn("right_hand_index_0_link", script_source)
        self.assertIn("right_hand_middle_1_link", script_source)

    def test_workstation_env_defaults_training_prior_to_visual_source_bundle(self):
        env_source = WORKSTATION_ENV_SCRIPT.read_text(encoding="utf-8")

        self.assertIn(
            f"export WALL_BRUSH_PRIOR=\"${{WALL_BRUSH_PRIOR:-/project/huyue/src/TrajGen/sample/Wall_Brush_27/{VISUAL_SOURCE_REF}}}\"",
            env_source,
        )
        self.assertNotIn(
            "export WALL_BRUSH_PRIOR=/project/huyue/src/TrajGen/sample/Wall_Brush_27/"
            "wall_brush_27_prior_references_dreamcontrol_staged250_standprefix_approach_stroke_recover.npz",
            env_source,
        )

    def test_full_body_task_reset_contract_matches_button_press_style(self):
        source = _source()
        term_block = _class_block(source, "WallBrushDreamControlTerminationsCfg")
        event_block = _class_block(source, "WallBrushDreamControlEventCfg")
        task_block = _class_block(source, CLASS_NAME)

        self.assertIn("class WallBrushDreamControlTerminationsCfg(WallBrushNoWallCollisionTerminationsCfg):", term_block)
        self.assertIn('torso_below_threshold = DoneTerm(func=root_below_threshold, params={"thres": 0.3})', term_block)
        self.assertIn('torso_angle_below_threshold = DoneTerm(func=root_angle_below_threshold, params={"thres": 0.5})', term_block)
        self.assertIn("self_collision_proxy = None", term_block)
        self.assertIn("func=reset_root_state_for_motion", event_block)
        self.assertIn('"offset_z": 0.0', event_block)
        self.assertIn("events: WallBrushDreamControlEventCfg", task_block)
        self.assertIn("torso_below_threshold", source)
        self.assertIn("torso_angle_below_threshold", source)

    def test_full_body_task_is_registered_and_forbidden_task_remains_non_default(self):
        init_source = INIT_SOURCE.read_text(encoding="utf-8")
        self.assertIn(f'id="{TASK_ID}"', init_source)
        self.assertIn(
            f"motion_tracking_wall_brush_env:{CLASS_NAME}",
            init_source,
        )

    def test_staged_wrappers_default_to_full_body_task_without_unconditional_resume(self):
        train_source = TRAIN_WRAPPER.read_text(encoding="utf-8")
        eval_source = EVAL_WRAPPER.read_text(encoding="utf-8")

        self.assertIn(f'TASK="${{1:-{BUTTONPRESS_ALIGNED_TASK_ID}}}"', train_source)
        self.assertIn(f'TASK="${{1:-{BUTTONPRESS_ALIGNED_TASK_ID}}}"', eval_source)
        self.assertNotIn(f'TASK="${{1:-{TASK_ID}}}"', train_source)
        self.assertNotIn(f'TASK="${{1:-{TASK_ID}}}"', eval_source)
        self.assertNotIn(f'TASK="${{1:-{FORBIDDEN_TASK_ID}}}"', train_source)
        self.assertNotIn(f'TASK="${{1:-{FORBIDDEN_TASK_ID}}}"', eval_source)
        self.assertIn("RESUME_ARGS=()", train_source)
        self.assertIn('"${RESUME_ARGS[@]}"', train_source)
        self.assertNotIn("  --resume \\\n", train_source)
        self.assertNotIn("reference_time_offset", train_source)
        self.assertNotIn("reference_time_offset", eval_source)
        self.assertNotIn("env.actions.joint_pos.scale", train_source)
        self.assertNotIn("env.actions.joint_pos.scale", eval_source)

    def test_main_policy_observes_five_future_reference_snapshots(self):
        obs_block = _class_block(_source(), "ObservationsCfg")

        self.assertIn("target_ref_curr = ObsTerm(func=target_ref", obs_block)
        self.assertIn("target_ref_t_plus_0p1 = ObsTerm(func=target_ref", obs_block)
        self.assertIn('params={"time_offset": 0.1, "visualize_markers": VISUALIZE_MARKERS}', obs_block)
        self.assertIn("target_ref_t_plus_0p2 = ObsTerm(func=target_ref", obs_block)
        self.assertIn('params={"time_offset": 0.2, "visualize_markers": VISUALIZE_MARKERS}', obs_block)
        self.assertIn("target_ref_t_plus_0p3 = ObsTerm(func=target_ref", obs_block)
        self.assertIn('params={"time_offset": 0.3, "visualize_markers": VISUALIZE_MARKERS}', obs_block)
        self.assertIn("target_ref_t_plus_0p4 = ObsTerm(func=target_ref", obs_block)
        self.assertIn('params={"time_offset": 0.4, "visualize_markers": VISUALIZE_MARKERS}', obs_block)
        self.assertNotIn("target_ref_next =", obs_block)
        self.assertNotIn("target_ref_next_next =", obs_block)

    def test_buttonpress_aligned_dedicated_wrappers_exist_and_force_main_contract(self):
        for wrapper in (BUTTONPRESS_TRAIN_WRAPPER, BUTTONPRESS_EVAL_WRAPPER, BUTTONPRESS_SMOKE_WRAPPER):
            self.assertTrue(wrapper.exists(), f"{wrapper} is missing")
            source = wrapper.read_text(encoding="utf-8")
            self.assertIn(BUTTONPRESS_ALIGNED_TASK_ID, source)
            self.assertIn(STAGED250_REF, source)
            self.assertIn("env.episode_length_s=10.0", source)
            self.assertNotIn(FORBIDDEN_TASK_ID, source)
            self.assertNotIn("AgileBase", source)
            self.assertNotIn("UpperBody", source)

        eval_source = BUTTONPRESS_EVAL_WRAPPER.read_text(encoding="utf-8")
        self.assertRegex(eval_source, r'NUM_STEPS="\$\{\d+:-500\}"')
        self.assertRegex(eval_source, r'VIDEO_LENGTH="\$\{\d+:-500\}"')
        self.assertIn('--num_steps "$NUM_STEPS"', eval_source)
        self.assertIn('--video_length "$VIDEO_LENGTH"', eval_source)

    def test_eval_reports_fall_reset_causes_and_first_active_step(self):
        eval_source = EVAL_SCRIPT.read_text(encoding="utf-8")

        self.assertIn("torso_below_termination_count", eval_source)
        self.assertIn("torso_angle_termination_count", eval_source)
        self.assertIn("first_active_step", eval_source)
        self.assertIn("min_root_z_m", eval_source)
        self.assertIn("min_root_cos_z", eval_source)
        self.assertIn("--trace_prior_ids", eval_source)
        self.assertIn("trace_rows", eval_source)
        self.assertIn("mean_active_action_delta_l2", eval_source)
        self.assertIn("mean_active_right_arm_action_delta_l2", eval_source)
        self.assertIn("mean_brush_tip_accel_mps2", eval_source)

    def test_eval_and_video_support_reference_action_mode(self):
        eval_source = EVAL_SCRIPT.read_text(encoding="utf-8")
        play_source = PLAY_SCRIPT.read_text(encoding="utf-8")

        self.assertIn("--reference_actions", eval_source)
        self.assertIn("action_mode_reference", eval_source)
        self.assertIn("--action_smoothing_alpha", eval_source)
        self.assertIn("smooth_actions", eval_source)
        self.assertIn("--reference_actions", play_source)
        self.assertIn("action_mode_reference", play_source)
        self.assertIn("--action_smoothing_alpha", play_source)
        self.assertIn("smooth_actions", play_source)

    def test_fixed_view_supports_no_checkpoint_zero_residual_playback(self):
        play_source = PLAY_SCRIPT.read_text(encoding="utf-8")

        self.assertIn("--zero_actions", play_source)
        self.assertIn("--skip_checkpoint", play_source)
        self.assertIn('resume_path = "zero_residual_no_checkpoint"', play_source)
        self.assertIn("args_cli.zero_actions or args_cli.skip_checkpoint", play_source)
        self.assertIn("torch.zeros((raw_env.num_envs, action_dim)", play_source)

    def test_kinematic_replay_renders_reference_robot_as_translucent_ghost(self):
        play_source = KINEMATIC_PLAY_SCRIPT.read_text(encoding="utf-8")
        ghost_block = _function_block(play_source, "_make_reference_robot_translucent")

        self.assertIn("--ghost_opacity", play_source)
        self.assertIn("--ghost_color", play_source)
        self.assertIn("UsdPreviewSurface", ghost_block)
        self.assertIn("CreateDisplayOpacityAttr", ghost_block)
        self.assertIn("UsdGeom.Subset", ghost_block)
        self.assertIn('prim.GetName() == "visuals"', ghost_block)
        self.assertIn("prim.SetInstanceable(False)", ghost_block)
        self.assertIn("sim_utils.PreviewSurfaceCfg", ghost_block)
        self.assertIn("sim_utils.bind_visual_material", ghost_block)
        self.assertIn("stronger_than_descendants=True", ghost_block)

    def test_kinematic_replay_alpha_composites_ghost_robot_over_background(self):
        play_source = KINEMATIC_PLAY_SCRIPT.read_text(encoding="utf-8")

        self.assertIn("--no_ghost_composite", play_source)
        self.assertIn("import numpy as np", play_source)
        self.assertIn("def _set_reference_robot_visibility", play_source)
        self.assertIn("def _alpha_composite_robot", play_source)
        self.assertIn("np.abs", play_source)
        self.assertIn("frame_with_robot = env.render()", play_source)
        self.assertIn("_set_reference_robot_visibility(stage, visual_paths, False)", play_source)
        self.assertIn("frame_without_robot = env.render()", play_source)
        self.assertIn("_alpha_composite_robot(frame_with_robot, frame_without_robot, args_cli.ghost_opacity)", play_source)

    def test_kinematic_replay_defaults_to_motion_lib_prior_writer(self):
        play_source = KINEMATIC_PLAY_SCRIPT.read_text(encoding="utf-8")

        self.assertIn("--reference_pose_source", play_source)
        self.assertIn('default="motion_lib_27"', play_source)
        self.assertIn('"npz_pose"', play_source)
        self.assertIn("def _write_motion_state", play_source)
        self.assertIn("motion_res = _write_motion_state(env.unwrapped, args_cli.prior_id, step)", play_source)
        self.assertIn("JointNamesOrder", play_source)

    def test_overlay_playback_renders_solid_policy_and_translucent_reference_in_one_video(self):
        play_source = OVERLAY_PLAY_SCRIPT.read_text(encoding="utf-8")

        self.assertIn("args_cli.checkpoint", play_source)
        self.assertIn("--zero_actions", play_source)
        self.assertIn("--skip_checkpoint", play_source)
        self.assertIn("--ghost_opacity", play_source)
        self.assertIn("RslRlVecEnvWrapper", play_source)
        self.assertIn("policy(obs)", play_source)
        self.assertIn("def _snapshot_robot_state", play_source)
        self.assertIn("def _restore_robot_state", play_source)
        self.assertIn("def _write_reference_robot_state", play_source)
        self.assertIn("def _alpha_composite_robot", play_source)
        self.assertIn("render_env = env.env", play_source)
        self.assertIn("frame_solid = render_env.render()", play_source)
        self.assertIn("_write_reference_robot_state(env.unwrapped, args_cli.prior_id, overlay_step)", play_source)
        self.assertIn("frame_reference = render_env.render()", play_source)
        self.assertIn("frame_background = render_env.render()", play_source)
        self.assertIn("_alpha_composite_robot(frame_solid, frame_reference, frame_background, args_cli.ghost_opacity)", play_source)

    def test_overlay_reference_ghost_defaults_to_motion_lib_prior_writer(self):
        play_source = OVERLAY_PLAY_SCRIPT.read_text(encoding="utf-8")

        self.assertIn("--reference_pose_source", play_source)
        self.assertIn('default="motion_lib_27"', play_source)
        self.assertIn('"npz_pose"', play_source)
        self.assertIn("def _write_reference_robot_state", play_source)
        self.assertIn("_write_reference_robot_state(env.unwrapped, args_cli.prior_id, overlay_step)", play_source)
        self.assertIn("JointNamesOrder", play_source)

    def test_replay_scripts_distinguish_visual_qpos_from_training_27dof_npz_modes(self):
        for script in (KINEMATIC_PLAY_SCRIPT, OVERLAY_PLAY_SCRIPT):
            play_source = script.read_text(encoding="utf-8")

            self.assertIn('"motion_lib_27"', play_source)
            self.assertIn('"dreamcontrol_27dof"', play_source)
            self.assertIn('"visual_qpos"', play_source)
            self.assertIn('"npz_pose"', play_source)
            self.assertIn("def _load_npz_pose_data(path: str, pose_source: str)", play_source)
            self.assertIn('if pose_source == "visual_qpos":', play_source)
            self.assertIn('"visual_qpos_36_from_kimodo_stage"', play_source)
            self.assertIn('if pose_source in ("dreamcontrol_27dof", "npz_pose"):', play_source)
            self.assertLess(
                play_source.index('if "dreamcontrol_dof_pos" in data.files:'),
                play_source.index('elif "dreamcontrol_dof_pos_29" in data.files:'),
            )
            self.assertIn('source_key = "dreamcontrol_dof_pos"', play_source)
            self.assertIn("duration_s=", play_source)

    def test_overlay_playback_marks_reference_brush_tip_separately_from_solid_tip(self):
        play_source = OVERLAY_PLAY_SCRIPT.read_text(encoding="utf-8")

        self.assertIn('REFERENCE_TIP_MARKER_PATH = "/Visuals/WallBrushOverlay/reference_brush_tip"', play_source)
        self.assertIn('prim_path="/Visuals/WallBrushOverlay/solid_brush_tip"', play_source)
        self.assertIn("prim_path=REFERENCE_TIP_MARKER_PATH", play_source)
        self.assertIn("def _set_marker_visibility", play_source)
        self.assertIn("def _update_solid_markers", play_source)
        self.assertIn("def _update_reference_tip_marker", play_source)
        self.assertIn("_set_marker_visibility(stage, REFERENCE_TIP_MARKER_PATH, False)", play_source)
        self.assertIn("_update_reference_tip_marker(env.unwrapped, markers)", play_source)
        self.assertIn("_set_marker_visibility(stage, REFERENCE_TIP_MARKER_PATH, True)", play_source)

    def test_overlay_alignment_debug_script_reports_prior_semantics_and_geometry(self):
        self.assertTrue(OVERLAY_DEBUG_SCRIPT.exists(), f"{OVERLAY_DEBUG_SCRIPT} is missing")
        debug_source = OVERLAY_DEBUG_SCRIPT.read_text(encoding="utf-8")

        self.assertIn('DEFAULT_DEBUG_FRAMES = tuple(range(0, 331, 30))', debug_source)
        self.assertIn("--output_dir", debug_source)
        self.assertIn("--debug_frames", debug_source)
        self.assertIn("debug_overlay_metrics.json", debug_source)
        self.assertIn("debug_frame_{frame:03d}.png", debug_source)
        self.assertIn('"prior_semantics"', debug_source)
        self.assertIn('"joint_pose_motion"', debug_source)
        self.assertIn('"raw_prior"', debug_source)
        self.assertIn('"decoded_prior"', debug_source)
        self.assertIn('"joint_name_mapping"', debug_source)
        self.assertIn('"model_tip_world"', debug_source)
        self.assertIn('"prior_tip_world"', debug_source)
        self.assertIn('"reference_tip_world"', debug_source)
        self.assertIn('"wall_plane_signed_distance"', debug_source)
        self.assertIn('"estimated_time_lag"', debug_source)
        self.assertIn('"candidate_reference_points"', debug_source)
        self.assertIn("--candidate_links", debug_source)
        self.assertIn("right_wrist_yaw_link", debug_source)
        self.assertIn("legacy_brush_offset", debug_source)
        self.assertIn('"T_sim_to_render"', debug_source)
        self.assertIn('"T_wall_to_world"', debug_source)
        self.assertIn('"T_root_to_world"', debug_source)
        self.assertIn('"determinant"', debug_source)
        self.assertIn('"inverse_roundtrip_error"', debug_source)
        self.assertIn("def _estimate_time_lag", debug_source)
        self.assertIn("def _joint_mapping_table", debug_source)
        self.assertIn("JointNamesOrder", debug_source)

    def test_eval_supports_default_joint_action_isolation_mode(self):
        eval_source = EVAL_SCRIPT.read_text(encoding="utf-8")

        self.assertIn("--default_actions", eval_source)
        self.assertIn("action_mode_default_joint_targets", eval_source)
        self.assertIn("default_joint_targets", eval_source)
        self.assertIn("args_cli.default_actions", eval_source)
        self.assertIn("args_cli.zero_actions or args_cli.skip_checkpoint", eval_source)

    def test_eval_supports_default_stand_reset_isolation_mode(self):
        eval_source = EVAL_SCRIPT.read_text(encoding="utf-8")

        self.assertIn("--default_stand_reset", eval_source)
        self.assertIn("def _reset_to_default_stand(", eval_source)
        self.assertIn("args_cli.default_stand_reset", eval_source)
        self.assertIn('"default_stand"', eval_source)
        self.assertIn('"motion_prior"', eval_source)

    def test_warmstart_task_stays_full_body_unlocked_and_softens_early_collision_penalty(self):
        source = _source()
        init_source = INIT_SOURCE.read_text(encoding="utf-8")
        warm_block = _class_block(source, "G1WallBrushNoWallCollisionDreamControlWarmstartEnvCfg")
        rewards_block = _class_block(source, "G1WallBrushDreamControlWarmstartRewards")

        self.assertIn("actions: ActionsCfg = ActionsCfg()", warm_block)
        self.assertIn("G1WallBrushDreamControlWarmstartRewards", warm_block)
        self.assertIn("fix_root_link = False", warm_block)
        self.assertIn("weight=-80.0", rewards_block)
        self.assertIn("brush_tip_contact = None", rewards_block)
        self.assertIn("brush_tip_contact_band = None", rewards_block)
        self.assertNotIn("G1_MINIMAL_CFG_FIXED_BASE", warm_block)
        self.assertNotIn("WallBrushUpperBody", warm_block)
        self.assertIn(f'id="{WARMSTART_TASK_ID}"', init_source)
        self.assertIn(
            "motion_tracking_wall_brush_env:G1WallBrushNoWallCollisionDreamControlWarmstartEnvCfg",
            init_source,
        )

    def test_warmstart_uses_low_initial_action_noise_runner(self):
        init_source = INIT_SOURCE.read_text(encoding="utf-8")
        agent_source = AGENT_SOURCE.read_text(encoding="utf-8")
        runner_block = _class_block(agent_source, "G1WallBrushWarmstartPPORunnerCfg")

        self.assertIn("self.policy.init_noise_std = 0.08", runner_block)
        self.assertIn("self.algorithm.entropy_coef = 0.0001", runner_block)
        self.assertIn("G1WallBrushWarmstartPPORunnerCfg", init_source)

    def test_balance_warmstart_is_full_body_short_horizon_standing_curriculum(self):
        source = _source()
        init_source = INIT_SOURCE.read_text(encoding="utf-8")
        balance_block = _class_block(source, "G1WallBrushNoWallCollisionDreamControlBalanceWarmstartEnvCfg")
        rewards_block = _class_block(source, "G1WallBrushDreamControlBalanceWarmstartRewards")

        self.assertIn("actions: ActionsCfg = ActionsCfg()", balance_block)
        self.assertIn("G1WallBrushDreamControlBalanceWarmstartRewards", balance_block)
        self.assertIn("fix_root_link = False", balance_block)
        self.assertIn("self.episode_length_s = 4.0", balance_block)
        self.assertIn("brush_tip_contact = None", rewards_block)
        self.assertIn("brush_tip_reference = None", rewards_block)
        self.assertIn("brush_tip_progress = None", rewards_block)
        self.assertIn("right_arm_action_reference = None", rewards_block)
        self.assertIn("lower_body_action_reference = None", rewards_block)
        self.assertNotIn("G1_MINIMAL_CFG_FIXED_BASE", balance_block)
        self.assertIn(f'id="{BALANCE_WARMSTART_TASK_ID}"', init_source)
        self.assertIn("G1WallBrushWarmstartPPORunnerCfg", init_source)

    def test_buttonpress_aligned_curricula_use_official_runner_and_light_rewards(self):
        source = _source()
        init_source = INIT_SOURCE.read_text(encoding="utf-8")
        aligned_block = _class_block(source, "G1WallBrushNoWallCollisionDreamControlButtonPressAlignedEnvCfg")
        balance_block = _class_block(source, "G1WallBrushNoWallCollisionDreamControlButtonPressBalanceEnvCfg")
        aligned_rewards = _class_block(source, "G1WallBrushDreamControlButtonPressAlignedRewards")
        balance_rewards = _class_block(source, "G1WallBrushDreamControlButtonPressBalanceRewards")

        self.assertIn("actions: ActionsCfg = ActionsCfg()", aligned_block)
        self.assertIn("actions: ActionsCfg = ActionsCfg()", balance_block)
        self.assertIn("fix_root_link = False", aligned_block)
        self.assertIn("fix_root_link = False", balance_block)
        self.assertIn("self.episode_length_s = 10.0", aligned_block)
        self.assertIn("self.episode_length_s = 4.0", balance_block)
        self.assertNotIn("G1_MINIMAL_CFG_FIXED_BASE", aligned_block)
        self.assertNotIn("G1_MINIMAL_CFG_FIXED_BASE", balance_block)

        self.assertIn("termination_penalty = RewTerm(func=mdp.is_terminated, weight=-400.0)", aligned_rewards)
        self.assertIn("alive_reward = RewTerm(func=mdp.is_alive, weight=1.0)", aligned_rewards)
        self.assertIn("joint_deviation_ref", aligned_rewards)
        self.assertIn("weight=-0.2", aligned_rewards)
        self.assertIn("keypts_deviation_ref", aligned_rewards)
        self.assertIn("weight=-0.05", aligned_rewards)
        self.assertIn("position_tracking_error", aligned_rewards)
        self.assertIn("orientation_tracking_error", aligned_rewards)
        self.assertIn("brush_tip_reference", aligned_rewards)
        self.assertIn("brush_tip_contact", aligned_rewards)
        self.assertNotIn("brush_tip_anchor_approach", aligned_rewards)
        self.assertNotIn("brush_tip_late_progress", aligned_rewards)
        self.assertIn("brush_tip_anchor_milestones", aligned_rewards)
        self.assertIn("root_upright", aligned_rewards)
        self.assertIn("root_height_floor", aligned_rewards)
        self.assertIn("root_upright", balance_rewards)
        self.assertIn("root_height_floor", balance_rewards)
        self.assertIn("joint_deviation_ref = None", balance_rewards)
        self.assertIn("brush_tip_reference = None", balance_rewards)

        self.assertIn(f'id="{BUTTONPRESS_BALANCE_TASK_ID}"', init_source)
        self.assertIn(f'id="{BUTTONPRESS_ALIGNED_TASK_ID}"', init_source)
        self.assertIn(
            "motion_tracking_wall_brush_env:G1WallBrushNoWallCollisionDreamControlButtonPressBalanceEnvCfg",
            init_source,
        )
        self.assertIn(
            "motion_tracking_wall_brush_env:G1WallBrushNoWallCollisionDreamControlButtonPressAlignedEnvCfg",
            init_source,
        )
        self.assertIn("rsl_rl_ppo_cfg:G1FlatPPORunnerCfg", init_source)

    def test_brush_proxy_uses_mount_link_plus_dreamcontrol_brush_offset(self):
        source = _source()
        eval_source = EVAL_SCRIPT.read_text(encoding="utf-8")
        play_source = PLAY_SCRIPT.read_text(encoding="utf-8")

        self.assertIn(f'BRUSH_LINK = "{BRUSH_MOUNT_LINK}"', source)
        self.assertNotIn(f'BRUSH_LINK = "{LEGACY_FINGERTIP_BRUSH_LINK}"', source)
        self.assertNotIn(f'BRUSH_LINK = "{WRIST_BRUSH_LINK}"', source)
        self.assertIn(f'default="{BRUSH_MOUNT_LINK}"', eval_source)
        self.assertIn(f'BRUSH_LINK = "{BRUSH_MOUNT_LINK}"', play_source)
        self.assertNotIn(f'default="{WRIST_BRUSH_LINK}"', eval_source)
        self.assertNotIn(f'BRUSH_LINK = "{WRIST_BRUSH_LINK}"', play_source)

        brush_tip_fn = re.search(
            r"def _brush_tip_pos\(env, asset_cfg: SceneEntityCfg, motion_res: dict\) -> torch.Tensor:\n(?P<body>.*?)(?=\n\n)",
            source,
            flags=re.DOTALL,
        )
        self.assertIsNotNone(brush_tip_fn)
        self.assertIn('motion_res["brush_offset"]', brush_tip_fn.group("body"))
        self.assertIn('return link_pos + motion_res["brush_offset"]', brush_tip_fn.group("body"))

    def test_standstill_row_contact_curriculum_keeps_warmstart_stability_and_adds_contact(self):
        source = _source()
        init_source = INIT_SOURCE.read_text(encoding="utf-8")
        env_block = _class_block(source, "G1WallBrushNoWallCollisionDreamControlStandStillRowContactEnvCfg")
        rewards_block = _class_block(source, "G1WallBrushDreamControlStandStillRowContactRewards")

        self.assertIn("actions: ActionsCfg = ActionsCfg()", env_block)
        self.assertIn("G1WallBrushDreamControlStandStillRowContactRewards", env_block)
        self.assertIn("fix_root_link = False", env_block)
        self.assertIn("self.episode_length_s = 10.0", env_block)
        self.assertNotIn("G1_MINIMAL_CFG_FIXED_BASE", env_block)

        self.assertIn("termination_penalty = RewTerm(func=mdp.is_terminated, weight=-8000.0)", rewards_block)
        self.assertIn("alive_reward = RewTerm(func=mdp.is_alive, weight=12.0)", rewards_block)
        self.assertIn("brush_tip_contact = RewTerm", rewards_block)
        self.assertIn("brush_tip_contact_band = RewTerm", rewards_block)
        self.assertIn("brush_tip_row = RewTerm", rewards_block)
        self.assertIn("brush_tip_progress = RewTerm", rewards_block)
        self.assertIn("stability_action_l2 = RewTerm(func=mdp.action_l2, weight=-0.01)", rewards_block)

        self.assertIn(f'id="{STANDSTILL_ROW_CONTACT_TASK_ID}"', init_source)
        self.assertIn(
            "motion_tracking_wall_brush_env:G1WallBrushNoWallCollisionDreamControlStandStillRowContactEnvCfg",
            init_source,
        )
        self.assertIn("G1WallBrushWarmstartPPORunnerCfg", init_source)

    def test_agile_base_task_is_root_unlocked_10s_and_registered(self):
        source = _source()
        init_source = INIT_SOURCE.read_text(encoding="utf-8")
        env_block = _class_block(source, AGILE_BASE_CLASS_NAME)

        self.assertIn(
            f"class {AGILE_BASE_CLASS_NAME}(G1WallBrushNoWallCollisionDreamControlEnvCfg):",
            env_block,
        )
        self.assertIn("actions: WallBrushAgileBaseActionsCfg = WallBrushAgileBaseActionsCfg()", env_block)
        self.assertIn("rewards: G1WallBrushDreamControlAgileBaseRewards", env_block)
        self.assertIn("G1_MINIMAL_CFG.replace", env_block)
        self.assertIn("fix_root_link = False", env_block)
        self.assertNotIn("G1_MINIMAL_CFG_FIXED_BASE", env_block)
        self.assertIn("self.decimation = 4", env_block)
        self.assertIn("self.episode_length_s = 10.0", env_block)
        self.assertIn("self.sim.dt = 0.005", env_block)
        self.assertIn(f'id="{AGILE_BASE_TASK_ID}"', init_source)
        self.assertIn(
            f"motion_tracking_wall_brush_env:{AGILE_BASE_CLASS_NAME}",
            init_source,
        )

    def test_buttonpress_aligned_antijitter_success_route_is_fixed(self):
        source = _source()
        init_source = INIT_SOURCE.read_text(encoding="utf-8")
        rewards_block = _class_block(source, "G1WallBrushDreamControlButtonPressAlignedAntiJitterRewards")
        env_block = _class_block(source, "G1WallBrushNoWallCollisionDreamControlButtonPressAlignedAntiJitterEnvCfg")

        self.assertIn(
            "class G1WallBrushDreamControlButtonPressAlignedAntiJitterRewards("
            "G1WallBrushDreamControlButtonPressAlignedRewards):",
            rewards_block,
        )
        self.assertIn("action_accel_l2 = RewTerm(func=action_accel_l2, weight=-0.006)", rewards_block)
        self.assertIn("brush_tip_smoothness = RewTerm", rewards_block)
        self.assertIn("self_collision_proxy = RewTerm", rewards_block)
        self.assertIn("nonbrush_wall_clearance = RewTerm", rewards_block)
        self.assertIn("RIGHT_HAND_NONBRUSH_LINKS = [", source)
        self.assertIn("for link in RIGHT_HAND_LINKS if link != BRUSH_LINK", source)
        self.assertIn("right_hand_nonbrush_wall_clearance = RewTerm", rewards_block)

        self.assertIn(
            "class G1WallBrushNoWallCollisionDreamControlButtonPressAlignedAntiJitterEnvCfg("
            "G1WallBrushNoWallCollisionDreamControlButtonPressAlignedEnvCfg",
            env_block,
        )
        self.assertIn("G1WallBrushDreamControlButtonPressAlignedAntiJitterRewards()", env_block)
        self.assertNotIn("G1_MINIMAL_CFG_FIXED_BASE", env_block)
        self.assertNotIn("fix_root_link = True", env_block)

        aligned_block = _class_block(source, "G1WallBrushNoWallCollisionDreamControlButtonPressAlignedEnvCfg")
        self.assertIn("actions: ActionsCfg = ActionsCfg()", aligned_block)
        self.assertIn("fix_root_link = False", aligned_block)
        self.assertIn("self.decimation = 4", aligned_block)
        self.assertIn("self.episode_length_s = 10.0", aligned_block)
        self.assertIn("self.sim.dt = 0.005", aligned_block)

        self.assertIn(f'id="{BUTTONPRESS_ALIGNED_ANTIJITTER_TASK_ID}"', init_source)
        self.assertIn(
            "motion_tracking_wall_brush_env:G1WallBrushNoWallCollisionDreamControlButtonPressAlignedAntiJitterEnvCfg",
            init_source,
        )
        self.assertNotIn("ButtonPressAlignedBodyGroupAntiJitter", source + init_source)

    def test_buttonpress_aligned_antijitter_wrappers_use_official_contract(self):
        train_source = BUTTONPRESS_ANTIJITTER_TRAIN_WRAPPER.read_text(encoding="utf-8")
        eval_source = BUTTONPRESS_ANTIJITTER_EVAL_WRAPPER.read_text(encoding="utf-8")
        sweep_source = BUTTONPRESS_ANTIJITTER_SWEEP_WRAPPER.read_text(encoding="utf-8")

        for script_source in (train_source, eval_source):
            self.assertIn(BUTTONPRESS_ALIGNED_ANTIJITTER_TASK_ID, script_source)
            self.assertIn(STAGED250_REF, script_source)
            self.assertIn("env.episode_length_s=10.0", script_source)
            self.assertIn("/root/autodl-tmp/envs/isaaclab", script_source)
            self.assertIn("/root/autodl-tmp/IsaacLab", script_source)
            self.assertNotIn("FIXED_BASE", script_source)
            self.assertNotIn("UpperBody", script_source)
            self.assertNotIn("BodyGroupAntiJitter", script_source)

        self.assertIn('MAX_ITERATIONS="${2:-300}"', train_source)
        self.assertIn('RESUME_ACTION_STD="${6:-0.0015}"', train_source)
        self.assertIn('NUM_ENVS="${2:-27}"', eval_source)
        self.assertIn('NUM_STEPS="${3:-500}"', eval_source)
        self.assertIn('VIDEO_LENGTH="${6:-500}"', eval_source)
        self.assertIn("remote_wall_brush_buttonpress_aligned_antijitter_eval.sh", sweep_source)

    def test_agile_base_action_freezes_lower_body_and_trains_right_arm_residual(self):
        source = _source()
        action_block = _class_block(source, "WallBrushAgileLowerBodyAction")
        action_cfg_block = _class_block(source, "WallBrushAgileLowerBodyActionCfg")
        actions_cfg_block = _class_block(source, "WallBrushAgileBaseActionsCfg")
        rewards_block = _class_block(source, "G1WallBrushDreamControlAgileBaseRewards")

        self.assertIn("class WallBrushAgileLowerBodyAction(ActionTerm):", action_block)
        self.assertIn("return 0", action_block)
        self.assertIn("fixed_command", action_block)
        self.assertIn("torch.jit.load", action_block)
        self.assertIn("_AGILE_TEACHER_INPUT_DIM = 83", action_block)
        self.assertIn("_AGILE_TEACHER_OUTPUT_DIM = 12", action_block)
        self.assertIn("set_joint_position_target", action_block)

        self.assertIn("class_type: type[ActionTerm] = WallBrushAgileLowerBodyAction", action_cfg_block)
        self.assertIn(AGILE_TEACHER_POLICY_DEFAULT_ROOT, source)
        self.assertIn(AGILE_TEACHER_POLICY_DEFAULT_FILE, source)
        self.assertIn(AGILE_TEACHER_POLICY_ENV, action_cfg_block)
        self.assertIn("fixed_command: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.70)", action_cfg_block)
        self.assertIn("joint_names: list[str] = AGILE_LOWER_BODY_JOINTS", action_cfg_block)

        self.assertIn("joint_pos = WallBrushMotionResidualJointPositionActionCfg", actions_cfg_block)
        self.assertIn("joint_names=[", actions_cfg_block)
        self.assertIn('"waist_yaw_joint"', actions_cfg_block)
        self.assertIn('"right_wrist_yaw_joint"', actions_cfg_block)
        self.assertIn("agile_lower_body = WallBrushAgileLowerBodyActionCfg", actions_cfg_block)

        self.assertIn("class G1WallBrushDreamControlAgileBaseRewards(G1WallBrushResidualAnchorRegularizedRewards):", rewards_block)
        self.assertIn("lower_body_action_reference = None", rewards_block)
        self.assertIn("right_arm_action_reference = None", rewards_block)

    def test_agile_teacher_contract_matches_exported_velocity_height_policy(self):
        assignments = _literal_assignments(_source())
        action_cfg_assignments = _literal_assignments(_class_block(_source(), "WallBrushAgileLowerBodyActionCfg"))

        expected_action_order = [
            "left_hip_pitch_joint",
            "right_hip_pitch_joint",
            "left_hip_roll_joint",
            "right_hip_roll_joint",
            "left_hip_yaw_joint",
            "right_hip_yaw_joint",
            "left_knee_joint",
            "right_knee_joint",
            "left_ankle_pitch_joint",
            "right_ankle_pitch_joint",
            "left_ankle_roll_joint",
            "right_ankle_roll_joint",
        ]
        expected_obs_order = [
            "left_hip_pitch_joint",
            "right_hip_pitch_joint",
            "waist_yaw_joint",
            "left_hip_roll_joint",
            "right_hip_roll_joint",
            "waist_roll_joint",
            "left_hip_yaw_joint",
            "right_hip_yaw_joint",
            "waist_pitch_joint",
            "left_knee_joint",
            "right_knee_joint",
            "left_shoulder_pitch_joint",
            "right_shoulder_pitch_joint",
            "left_ankle_pitch_joint",
            "right_ankle_pitch_joint",
            "left_shoulder_roll_joint",
            "right_shoulder_roll_joint",
            "left_ankle_roll_joint",
            "right_ankle_roll_joint",
            "left_shoulder_yaw_joint",
            "right_shoulder_yaw_joint",
            "left_elbow_joint",
            "right_elbow_joint",
            "left_wrist_roll_joint",
            "right_wrist_roll_joint",
            "left_wrist_pitch_joint",
            "right_wrist_pitch_joint",
            "left_wrist_yaw_joint",
            "right_wrist_yaw_joint",
        ]
        expected_action_scale = [
            0.5475464463233948,
            0.5475464463233948,
            0.3506614565849304,
            0.3506614565849304,
            0.5475464463233948,
            0.5475464463233948,
            0.3506614565849304,
            0.3506614565849304,
            0.4385773241519928,
            0.4385773241519928,
            0.4385773241519928,
            0.4385773241519928,
        ]

        self.assertEqual(assignments["AGILE_LOWER_BODY_JOINTS"], expected_action_order)
        self.assertEqual(assignments["AGILE_TEACHER_JOINT_OBS_ORDER"], expected_obs_order)
        self.assertIn("AGILE_LOWER_BODY_POLICY_OUTPUT_SCALE_ORDERED", assignments)
        self.assertEqual(assignments["AGILE_LOWER_BODY_POLICY_OUTPUT_SCALE_ORDERED"], expected_action_scale)
        self.assertEqual(action_cfg_assignments["fixed_command"], (0.0, 0.0, 0.0, 0.70))

    def test_falcon_residual8d_task_is_new_root_unlocked_agile_teacher_task(self):
        source = _source()
        init_source = INIT_SOURCE.read_text(encoding="utf-8")
        env_block = _class_block(source, FALCON_RESIDUAL8D_CLASS_NAME)
        rewards_block = _class_block(source, FALCON_RESIDUAL8D_REWARDS_CLASS_NAME)
        actions_block = _class_block(source, "WallBrushFalconResidual8DActionsCfg")

        self.assertIn(
            f"class {FALCON_RESIDUAL8D_CLASS_NAME}(G1WallBrushNoWallCollisionDreamControlEnvCfg):",
            env_block,
        )
        self.assertIn(
            "actions: WallBrushFalconResidual8DActionsCfg = WallBrushFalconResidual8DActionsCfg()",
            env_block,
        )
        self.assertIn("rewards: G1WallBrushDreamControlFalconResidual8DRewards", env_block)
        self.assertIn("G1_MINIMAL_CFG.replace", env_block)
        self.assertIn("fix_root_link = False", env_block)
        self.assertIn("self.decimation = 4", env_block)
        self.assertIn("self.episode_length_s = 10.0", env_block)
        self.assertIn("self.sim.dt = 0.005", env_block)
        self.assertNotIn("G1_MINIMAL_CFG_FIXED_BASE", env_block)
        self.assertNotIn("fix_root_link = True", env_block)

        self.assertIn("joint_pos = WallBrushMotionResidualJointPositionActionCfg", actions_block)
        self.assertIn("agile_lower_body = WallBrushAgileLowerBodyActionCfg", actions_block)
        for joint_name in FALCON_RESIDUAL8D_JOINTS:
            self.assertIn(f'"{joint_name}"', actions_block)
        self.assertNotIn('"waist_roll_joint"', actions_block)
        self.assertNotIn('"waist_pitch_joint"', actions_block)
        self.assertIn("scale=0.06", actions_block)
        self.assertIn('reference_mode="current"', actions_block)
        self.assertIn(AGILE_TEACHER_POLICY_DEFAULT_ROOT, source)
        self.assertIn(AGILE_TEACHER_POLICY_DEFAULT_FILE, source)
        self.assertIn(AGILE_TEACHER_POLICY_ENV, source)

        self.assertIn("virtual_wall_force_band = RewTerm", rewards_block)
        self.assertIn("brush_normal_alignment = RewTerm", rewards_block)
        self.assertIn("residual_action_l2 = RewTerm(func=mdp.action_l2, weight=-0.025)", rewards_block)
        self.assertIn("action_rate_l2 = RewTerm(func=mdp.action_rate_l2, weight=-0.012)", rewards_block)
        self.assertIn("action_accel_l2 = RewTerm(func=action_accel_l2, weight=-0.004)", rewards_block)
        self.assertIn("left_arm_wall_clearance = RewTerm", rewards_block)
        self.assertIn("self_collision_proxy = RewTerm", rewards_block)

        self.assertIn(f'id="{FALCON_RESIDUAL8D_TASK_ID}"', init_source)
        self.assertIn(f"motion_tracking_wall_brush_env:{FALCON_RESIDUAL8D_CLASS_NAME}", init_source)
        self.assertIn("rsl_rl_ppo_cfg:G1WallBrushPPORunnerCfg", init_source)
        self.assertNotIn("ButtonPressAlignedBodyGroupAntiJitter", source + init_source)

    def test_falcon_residual8d_wrappers_use_existing_env_and_no_checkpoint_zero_residual(self):
        eval_script = EVAL_SCRIPT.read_text(encoding="utf-8")
        self.assertIn("--skip_checkpoint", eval_script)
        self.assertIn('resume_path = "zero_residual_no_checkpoint"', eval_script)
        self.assertIn("args_cli.skip_checkpoint", eval_script)

        for wrapper in (
            FALCON_RESIDUAL8D_TRAIN_WRAPPER,
            FALCON_RESIDUAL8D_EVAL_WRAPPER,
            FALCON_RESIDUAL8D_SMOKE_WRAPPER,
        ):
            self.assertTrue(wrapper.exists(), f"{wrapper} is missing")
            source = wrapper.read_text(encoding="utf-8")
            self.assertIn(FALCON_RESIDUAL8D_TASK_ID, source)
            self.assertIn(STAGED250_REF, source)
            self.assertIn("/root/autodl-tmp/envs/isaaclab", source)
            self.assertIn("/root/autodl-tmp/IsaacLab", source)
            self.assertIn("env.episode_length_s=10.0", source)
            self.assertNotIn("ButtonPressAlignedAntiJitter", source)
            self.assertNotIn("BodyGroupAntiJitter", source)
            self.assertNotIn("FIXED_BASE", source)
            self.assertNotIn("UpperBody", source)

        eval_source = FALCON_RESIDUAL8D_EVAL_WRAPPER.read_text(encoding="utf-8")
        smoke_source = FALCON_RESIDUAL8D_SMOKE_WRAPPER.read_text(encoding="utf-8")
        train_source = FALCON_RESIDUAL8D_TRAIN_WRAPPER.read_text(encoding="utf-8")
        self.assertIn('ZERO_ACTIONS="${5:-1}"', eval_source)
        self.assertIn("--skip_checkpoint", eval_source)
        self.assertIn("--zero_actions", eval_source)
        self.assertIn('MAX_ITERATIONS="${2:-1}"', smoke_source)
        self.assertIn("bash scripts/remote_wall_brush_falcon_residual8d_eval.sh", smoke_source)
        self.assertIn('MAX_ITERATIONS="${2:-5}"', train_source)
        self.assertIn("RESUME_ARGS=()", train_source)
        self.assertNotIn("--resume", train_source)


if __name__ == "__main__":
    unittest.main()
