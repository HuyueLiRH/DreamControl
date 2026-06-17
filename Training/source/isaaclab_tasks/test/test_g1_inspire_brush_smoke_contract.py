import ast
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[3]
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
SMOKE_SCRIPT = REPO_ROOT / "scripts" / "reinforcement_learning" / "rsl_rl" / "smoke_g1_inspire_brush_mount.py"
WALL_NO_CONTACT_SCRIPT = (
    REPO_ROOT
    / "scripts"
    / "reinforcement_learning"
    / "rsl_rl"
    / "smoke_g1_inspire_brush_mount_wall_no_contact.py"
)
WALL_LIGHT_CONTACT_SCRIPT = (
    REPO_ROOT
    / "scripts"
    / "reinforcement_learning"
    / "rsl_rl"
    / "smoke_g1_inspire_brush_mount_wall_light_contact.py"
)
ROOT_PROBE_SCRIPT = (
    REPO_ROOT
    / "scripts"
    / "reinforcement_learning"
    / "rsl_rl"
    / "smoke_g1_inspire_articulation_root_probe.py"
)
JOINT_MAPPING_SCRIPT = (
    REPO_ROOT
    / "scripts"
    / "reinforcement_learning"
    / "rsl_rl"
    / "inspect_g1_inspire_27dof_mapping.py"
)
WHOLEBODY_FK_SCRIPT = (
    REPO_ROOT
    / "scripts"
    / "reinforcement_learning"
    / "rsl_rl"
    / "validate_g1_inspire_wholebody_fk.py"
)
TASK_SMOKE_SCRIPT = (
    REPO_ROOT
    / "scripts"
    / "reinforcement_learning"
    / "rsl_rl"
    / "smoke_wall_brush_task_reset.py"
)
TRAIN_SCRIPT = REPO_ROOT / "scripts" / "reinforcement_learning" / "rsl_rl" / "train.py"
WORKSTATION_FALCON_TRAIN_WRAPPER = REPO_ROOT / "scripts" / "workstation_wall_brush_falcon_residual8d_train.sh"
DEBUG_METRICS_SCRIPT = (
    REPO_ROOT / "scripts" / "reinforcement_learning" / "rsl_rl" / "debug_wall_brush_task_metrics.py"
)
PRIOR_ALIGNMENT_SCRIPT = (
    REPO_ROOT / "scripts" / "reinforcement_learning" / "rsl_rl" / "check_wall_brush_prior_alignment.py"
)


def _top_level_assignments(path: Path):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    assignments = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            try:
                assignments[node.targets[0].id] = ast.literal_eval(node.value)
            except (ValueError, TypeError):
                pass
    return assignments


class G1InspireBrushSmokeContractTest(unittest.TestCase):
    def test_smoke_script_uses_original_inspire_usd_and_proximal_mount(self):
        self.assertTrue(SMOKE_SCRIPT.exists(), f"missing smoke script: {SMOKE_SCRIPT}")
        source = SMOKE_SCRIPT.read_text(encoding="utf-8")

        self.assertIn("g1_29dof_inspire_hand.usd", source)
        self.assertIn("--usd_path", source)
        self.assertIn("--fix_root_link", source)
        self.assertIn("--disable_gravity", source)
        self.assertIn("DEFAULT_USD_PATH_SUFFIX", source)
        self.assertIn("usd_path_source", source)
        self.assertIn("R_middle_proximal", source)
        self.assertIn("right_hand_middle_0_link", source)
        self.assertIn("smoke_result.json", source)

        forbidden_snippets = [
            "RemoveAPI",
            "PhysxMimicJointAPI",
            "Flatten()",
            "root_joint",
            "ArticulationRootAPI.Apply",
            "Export(",
        ]
        for snippet in forbidden_snippets:
            self.assertNotIn(snippet, source)

    def test_wholebody_wall_brush_task_variant_is_isolated(self):
        self.assertTrue(TASK_FILE.exists(), f"missing task file: {TASK_FILE}")
        self.assertTrue(REGISTRY_FILE.exists(), f"missing registry file: {REGISTRY_FILE}")
        task_source = TASK_FILE.read_text(encoding="utf-8")
        registry_source = REGISTRY_FILE.read_text(encoding="utf-8")

        required_task_snippets = [
            'G1_INSPIRE_WHOLEBODY_USD_ENV = "G1_INSPIRE_WHOLEBODY_USD"',
            'G1_INSPIRE_WHOLEBODY_BRUSH_LINK = "R_middle_proximal"',
            "G1WallBrushDreamControlG1InspireWholebodySmokeRewards",
            "G1WallBrushNoWallCollisionDreamControlButtonPressAlignedAntiJitterG1InspireWholebodySmokeEnvCfg",
            "ImplicitActuatorCfg",
            "self.scene.robot.spawn.usd_path = _g1_inspire_wholebody_usd_path()",
            "self.scene.robot.spawn.articulation_props.fix_root_link = False",
            "self.scene.robot.actuators[\"hands\"]",
            "SceneEntityCfg(\"robot\", body_names=[G1_INSPIRE_WHOLEBODY_BRUSH_LINK])",
        ]
        for snippet in required_task_snippets:
            self.assertIn(snippet, task_source)

        new_task_id = (
            "Isaac-Motion-Tracking-Wall-Brush-NoWallCollision-DreamControl-"
            "ButtonPressAlignedAntiJitter-G1InspireWholebodySmoke-v0"
        )
        self.assertIn(new_task_id, registry_source)
        self.assertIn(
            "G1WallBrushNoWallCollisionDreamControlButtonPressAlignedAntiJitterG1InspireWholebodySmokeEnvCfg",
            registry_source,
        )
        self.assertIn("ButtonPressAlignedAntiJitter-v0", registry_source)

    def test_kimodo_wall_brush_task_variant_is_isolated(self):
        self.assertTrue(TASK_FILE.exists(), f"missing task file: {TASK_FILE}")
        self.assertTrue(REGISTRY_FILE.exists(), f"missing registry file: {REGISTRY_FILE}")
        task_source = TASK_FILE.read_text(encoding="utf-8")
        registry_source = REGISTRY_FILE.read_text(encoding="utf-8")

        required_task_snippets = [
            'KIMODO_G1SKEL34_USD_ENV = "KIMODO_G1SKEL34_USD"',
            "g1_kimodo_g1skel34_robot_only_collision_attached.usd",
            'KIMODO_BRUSH_LINK = "right_" "wrist_yaw_link"',
            "G1WallBrushDreamControlKimodoSmokeRewards",
            "feet_slide = None",
            "G1WallBrushNoWallCollisionDreamControlKimodoSmokeEnvCfg",
            "self.scene.robot.spawn.articulation_props.fix_root_link = False",
            'self.scene.robot.articulation_root_prim_path = "/pelvis/pelvis"',
            "self.scene.robot.spawn.usd_path = _kimodo_g1skel34_usd_path()",
            'self.scene.robot.actuators.pop("hands", None)',
            "self.scene.contact_forces = None",
            'SceneEntityCfg("robot", body_names=[KIMODO_BRUSH_LINK])',
            "actions: ActionsCfg = ActionsCfg()",
        ]
        for snippet in required_task_snippets:
            self.assertIn(snippet, task_source)

        self.assertIn(
            "Isaac-Motion-Tracking-Wall-Brush-NoWallCollision-DreamControl-KimodoSmoke-v0",
            registry_source,
        )
        self.assertIn("G1WallBrushNoWallCollisionDreamControlKimodoSmokeEnvCfg", registry_source)

    def test_kimodo_falcon_residual8d_task_variant_is_isolated(self):
        self.assertTrue(TASK_FILE.exists(), f"missing task file: {TASK_FILE}")
        self.assertTrue(REGISTRY_FILE.exists(), f"missing registry file: {REGISTRY_FILE}")
        task_source = TASK_FILE.read_text(encoding="utf-8")
        registry_source = REGISTRY_FILE.read_text(encoding="utf-8")

        required_task_snippets = [
            "G1WallBrushDreamControlKimodoFalconResidual8DRewards",
            "G1WallBrushNoWallCollisionDreamControlKimodoFalconResidual8DEnvCfg",
            "G1WallBrushNoWallCollisionDreamControlKimodoSmokeEnvCfg",
            "actions: WallBrushFalconResidual8DActionsCfg = WallBrushFalconResidual8DActionsCfg()",
            "rewards: G1WallBrushDreamControlKimodoFalconResidual8DRewards",
            'SceneEntityCfg("robot", body_names=[KIMODO_BRUSH_LINK])',
            "agile_lower_body = WallBrushAgileLowerBodyActionCfg(asset_name=\"robot\")",
            "self.scene.robot.spawn.usd_path = _kimodo_g1skel34_usd_path()",
            "self.scene.contact_forces = None",
        ]
        for snippet in required_task_snippets:
            self.assertIn(snippet, task_source)

        self.assertIn(
            "Isaac-Motion-Tracking-Wall-Brush-NoWallCollision-DreamControl-KimodoFalconResidual8D-v0",
            registry_source,
        )
        self.assertIn("G1WallBrushNoWallCollisionDreamControlKimodoFalconResidual8DEnvCfg", registry_source)

    def test_wall_brush_task_reset_smoke_script_contract(self):
        self.assertTrue(TASK_SMOKE_SCRIPT.exists(), f"missing task smoke script: {TASK_SMOKE_SCRIPT}")
        source = TASK_SMOKE_SCRIPT.read_text(encoding="utf-8")
        required_snippets = [
            "smoke_wall_brush_task_reset",
            "parse_env_cfg",
            "gym.make",
            "env.reset()",
            "env.step",
            "single_action_space",
            "configuration_parse_ok",
            "obs_finite",
            "reward_finite",
            "termination_finite",
            "smoke_result.json",
        ]
        for snippet in required_snippets:
            self.assertIn(snippet, source)
        self.assertNotIn("hydra_task_config", source)

    def test_kimodo_no_retreat_experiment_variants_are_isolated(self):
        self.assertTrue(TASK_FILE.exists(), f"missing task file: {TASK_FILE}")
        self.assertTrue(REGISTRY_FILE.exists(), f"missing registry file: {REGISTRY_FILE}")
        task_source = TASK_FILE.read_text(encoding="utf-8")
        registry_source = REGISTRY_FILE.read_text(encoding="utf-8")

        required_task_snippets = [
            "reset_wall_brush_no_retreat_buffers",
            "base_to_wall_standoff_reward",
            "early_retreat_penalty",
            "hand_distance_growth_penalty",
            "base_retreat_over_threshold",
            "right_hand_dense_position_reward",
            "right_hand_wall_normal_alignment_reward",
            "right_hand_tangential_velocity_reward",
            "right_hand_normal_velocity_penalty",
            "right_arm_joint_prior_tracking_reward",
            "WallBrushRightArmResidual16DActionsCfg",
            "class WallBrushRightArmResidual16DActionsCfg(ActionsCfgBase):\n    joint_pos = None",
            "G1WallBrushDreamControlKimodoDebugRewards",
            "G1WallBrushDreamControlKimodoNoRetreatRewards",
            "G1WallBrushDreamControlKimodoCurriculumCloseStartRewards",
            "G1WallBrushDreamControlKimodoHandDenseRewards",
            "G1WallBrushDreamControlKimodoStrictPriorRewards",
            "G1WallBrushDreamControlKimodoRightArmResidual16DRewards",
            "G1WallBrushNoWallCollisionDreamControlKimodoDebugEnvCfg",
            "G1WallBrushNoWallCollisionDreamControlKimodoNoRetreatEnvCfg",
            "G1WallBrushNoWallCollisionDreamControlKimodoCurriculumCloseStartEnvCfg",
            "G1WallBrushNoWallCollisionDreamControlKimodoHandDenseEnvCfg",
            "G1WallBrushNoWallCollisionDreamControlKimodoStrictPriorEnvCfg",
            "G1WallBrushNoWallCollisionDreamControlKimodoRightArmResidual16DEnvCfg",
        ]
        for snippet in required_task_snippets:
            self.assertIn(snippet, task_source)

        for task_id in [
            "Isaac-Motion-Tracking-Wall-Brush-NoWallCollision-DreamControl-KimodoFalconResidual8D-Debug-v0",
            "Isaac-Motion-Tracking-Wall-Brush-NoWallCollision-DreamControl-KimodoFalconResidual8D-NoRetreat-v0",
            "Isaac-Motion-Tracking-Wall-Brush-NoWallCollision-DreamControl-KimodoFalconResidual8D-CurriculumCloseStart-v0",
            "Isaac-Motion-Tracking-Wall-Brush-NoWallCollision-DreamControl-KimodoFalconResidual8D-HandDense-v0",
            "Isaac-Motion-Tracking-Wall-Brush-NoWallCollision-DreamControl-KimodoFalconResidual8D-StrictPrior-v0",
            "Isaac-Motion-Tracking-Wall-Brush-NoWallCollision-DreamControl-KimodoFalconResidual8D-RightArmResidual16D-v0",
        ]:
            self.assertIn(task_id, registry_source)

        self.assertIn(
            "Isaac-Motion-Tracking-Wall-Brush-NoWallCollision-DreamControl-KimodoFalconResidual8D-v0",
            registry_source,
        )

    def test_curriculum_no_retreat_strict_prior_rightarm16d_variant_contract(self):
        self.assertTrue(TASK_FILE.exists(), f"missing task file: {TASK_FILE}")
        self.assertTrue(REGISTRY_FILE.exists(), f"missing registry file: {REGISTRY_FILE}")
        task_source = TASK_FILE.read_text(encoding="utf-8")
        registry_source = REGISTRY_FILE.read_text(encoding="utf-8")

        required_task_snippets = [
            "return torch.tensor(float(stage), device=env.device)",
            "wall_brush_curriculum_stage_tensor",
            "right_hand_dense_position_curriculum_reward",
            "base_drift_penalty",
            "G1WallBrushDreamControlKimodoCurriculumNoRetreatStrictPriorRightArm16DRewards",
            "G1WallBrushNoWallCollisionDreamControlKimodoCurriculumNoRetreatStrictPriorRightArm16DEnvCfg",
            "actions: WallBrushRightArmResidual16DActionsCfg = WallBrushRightArmResidual16DActionsCfg()",
            "curriculum: WallBrushKimodoCloseStartCurriculumCfg = WallBrushKimodoCloseStartCurriculumCfg()",
            "foot_slip_from_reset_penalty",
            "self.scene.contact_forces = None",
            "self.sim.physx.gpu_max_rigid_patch_count",
            "right_hand_dense_position = RewTerm(",
            "feet_slide = RewTerm(",
            "nonbrush_wall_clearance = RewTerm(",
            "base_drift = RewTerm(",
        ]
        for snippet in required_task_snippets:
            self.assertIn(snippet, task_source)
        self.assertNotIn("return torch.full((env.scene.num_envs,), float(stage)", task_source)

        self.assertIn(
            "Isaac-Motion-Tracking-Wall-Brush-Curriculum-NoRetreat-StrictPrior-RightArm16D-v0",
            registry_source,
        )
        self.assertIn(
            "G1WallBrushNoWallCollisionDreamControlKimodoCurriculumNoRetreatStrictPriorRightArm16DEnvCfg",
            registry_source,
        )

    def test_train_supports_no_random_episode_length_and_wrapper_passthrough(self):
        self.assertTrue(TRAIN_SCRIPT.exists(), f"missing train script: {TRAIN_SCRIPT}")
        self.assertTrue(
            WORKSTATION_FALCON_TRAIN_WRAPPER.exists(),
            f"missing workstation wrapper: {WORKSTATION_FALCON_TRAIN_WRAPPER}",
        )
        train_source = TRAIN_SCRIPT.read_text(encoding="utf-8")
        wrapper_source = WORKSTATION_FALCON_TRAIN_WRAPPER.read_text(encoding="utf-8")

        for snippet in [
            "--no_init_at_random_ep_len",
            "init_at_random_ep_len = not args_cli.no_init_at_random_ep_len",
            "init_at_random_ep_len=init_at_random_ep_len",
            "init_at_random_ep_len.txt",
        ]:
            self.assertIn(snippet, train_source)

        for snippet in [
            'EXTRA_ARGS=("${@:4}")',
            '"${EXTRA_ARGS[@]}"',
            "--resume",
            "--reset_optimizer_on_resume",
            "--resume_action_std",
            "--no_init_at_random_ep_len",
        ]:
            self.assertIn(snippet, wrapper_source)

    def test_wall_brush_debug_and_prior_alignment_scripts_exist(self):
        for path in (DEBUG_METRICS_SCRIPT, PRIOR_ALIGNMENT_SCRIPT):
            self.assertTrue(path.exists(), f"missing diagnostics script: {path}")

        debug_source = DEBUG_METRICS_SCRIPT.read_text(encoding="utf-8")
        for snippet in [
            "debug_wall_brush_task_metrics",
            "base_to_wall_distance",
            "base_to_wall_delta_from_reset",
            "right_hand_pos_error",
            "right_hand_ori_error",
            "right_hand_velocity_error",
            "right_arm_joint_prior_error",
            "action_residual_norm",
            "reward_terms_raw",
            "reward_terms_weighted",
            "np.savez",
            "to_csv",
            "RecordVideo",
        ]:
            self.assertIn(snippet, debug_source)

        prior_source = PRIOR_ALIGNMENT_SCRIPT.read_text(encoding="utf-8")
        for snippet in [
            "check_wall_brush_prior_alignment",
            "WALL_BRUSH_PRIOR",
            "dreamcontrol_brush_tip_ref",
            "dreamcontrol_root_pos",
            "root_wall_distance",
            "hand_target_distance",
            "orientation_error",
            "tangential_velocity_error",
            "play_wall_brush_kinematic_prior.py",
            "np.savez",
            "to_csv",
        ]:
            self.assertIn(snippet, prior_source)

    def test_smoke_script_has_importable_defaults(self):
        self.assertTrue(SMOKE_SCRIPT.exists(), f"missing smoke script: {SMOKE_SCRIPT}")
        assignments = _top_level_assignments(SMOKE_SCRIPT)

        self.assertEqual(assignments.get("DEFAULT_BRUSH_BODY"), "R_middle_proximal")
        self.assertEqual(assignments.get("LEGACY_BRUSH_BODY"), "right_hand_middle_0_link")
        self.assertEqual(assignments.get("DEFAULT_USD_PATH_SUFFIX"), "Robots/Unitree/G1/g1_29dof_inspire_hand.usd")
        self.assertEqual(assignments.get("DEFAULT_STEPS"), 100)

    def test_wall_no_contact_smoke_script_contract(self):
        self.assertTrue(WALL_NO_CONTACT_SCRIPT.exists(), f"missing smoke script: {WALL_NO_CONTACT_SCRIPT}")
        source = WALL_NO_CONTACT_SCRIPT.read_text(encoding="utf-8")

        required_snippets = [
            "g1_29dof_inspire_hand.usd",
            "--usd_path",
            "--fix_root_link",
            "--disable_gravity",
            "DEFAULT_USD_PATH_SUFFIX",
            "usd_path_source",
            "R_middle_proximal",
            "right_hand_middle_0_link",
            "g1_inspire_original_usd_fixed_base_brush_mount_wall_no_contact",
            "/World/envs/env_0/Wall",
            "contact_expected",
            "contact_observed",
            "wall_clearance_m",
            "brush_offset_is_calibrated",
            "smoke_result.json",
        ]
        for snippet in required_snippets:
            self.assertIn(snippet, source)

        forbidden_snippets = [
            "RemoveAPI",
            "PhysxMimicJointAPI",
            "Flatten()",
            "root_joint",
            "ArticulationRootAPI.Apply",
            "Export(",
        ]
        for snippet in forbidden_snippets:
            self.assertNotIn(snippet, source)

    def test_wall_no_contact_smoke_script_has_importable_defaults(self):
        self.assertTrue(WALL_NO_CONTACT_SCRIPT.exists(), f"missing smoke script: {WALL_NO_CONTACT_SCRIPT}")
        assignments = _top_level_assignments(WALL_NO_CONTACT_SCRIPT)

        self.assertEqual(assignments.get("DEFAULT_BRUSH_BODY"), "R_middle_proximal")
        self.assertEqual(assignments.get("LEGACY_BRUSH_BODY"), "right_hand_middle_0_link")
        self.assertEqual(assignments.get("DEFAULT_USD_PATH_SUFFIX"), "Robots/Unitree/G1/g1_29dof_inspire_hand.usd")
        self.assertEqual(assignments.get("DEFAULT_STEPS"), 100)
        self.assertEqual(assignments.get("DEFAULT_WALL_PATH"), "/World/envs/env_0/Wall")
        self.assertGreaterEqual(assignments.get("DEFAULT_WALL_CLEARANCE_M"), 0.5)

    def test_wall_light_contact_smoke_script_contract(self):
        self.assertTrue(WALL_LIGHT_CONTACT_SCRIPT.exists(), f"missing smoke script: {WALL_LIGHT_CONTACT_SCRIPT}")
        source = WALL_LIGHT_CONTACT_SCRIPT.read_text(encoding="utf-8")

        required_snippets = [
            "g1_29dof_inspire_hand.usd",
            "--usd_path",
            "--fix_root_link",
            "--disable_gravity",
            "DEFAULT_USD_PATH_SUFFIX",
            "usd_path_source",
            "R_middle_proximal",
            "right_hand_middle_0_link",
            "g1_inspire_original_usd_fixed_base_brush_mount_wall_light_contact",
            "/World/envs/env_0/Wall",
            "BrushSmokeCollider",
            "brush_collision_enabled",
            "wall_collision_enabled",
            "contact_sensor_or_query_ready",
            "contact_expected",
            "contact_observed",
            "contact_force_finite",
            "max_contact_force_finite",
            "articulation_state_finite",
            "target_penetration_m",
            "brush_offset_is_calibrated",
            "smoke_result.json",
            "ContactSensorCfg",
        ]
        for snippet in required_snippets:
            self.assertIn(snippet, source)

        forbidden_snippets = [
            "RemoveAPI",
            "PhysxMimicJointAPI",
            "Flatten()",
            "root_joint",
            "ArticulationRootAPI.Apply",
            "Export(",
        ]
        for snippet in forbidden_snippets:
            self.assertNotIn(snippet, source)

    def test_wall_light_contact_smoke_script_has_importable_defaults(self):
        self.assertTrue(WALL_LIGHT_CONTACT_SCRIPT.exists(), f"missing smoke script: {WALL_LIGHT_CONTACT_SCRIPT}")
        assignments = _top_level_assignments(WALL_LIGHT_CONTACT_SCRIPT)

        self.assertEqual(assignments.get("DEFAULT_BRUSH_BODY"), "R_middle_proximal")
        self.assertEqual(assignments.get("LEGACY_BRUSH_BODY"), "right_hand_middle_0_link")
        self.assertEqual(assignments.get("DEFAULT_USD_PATH_SUFFIX"), "Robots/Unitree/G1/g1_29dof_inspire_hand.usd")
        self.assertEqual(assignments.get("DEFAULT_STEPS"), 100)
        self.assertEqual(assignments.get("DEFAULT_WALL_PATH"), "/World/envs/env_0/Wall")
        self.assertEqual(assignments.get("DEFAULT_BRUSH_COLLIDER_NAME"), "BrushSmokeCollider")
        self.assertGreater(assignments.get("DEFAULT_COLLIDER_RADIUS_M"), 0.0)
        self.assertGreater(assignments.get("DEFAULT_TARGET_PENETRATION_M"), 0.0)

    def test_articulation_root_probe_script_contract(self):
        self.assertTrue(ROOT_PROBE_SCRIPT.exists(), f"missing smoke script: {ROOT_PROBE_SCRIPT}")
        source = ROOT_PROBE_SCRIPT.read_text(encoding="utf-8")

        required_snippets = [
            "g1_29dof_inspire_hand.usd",
            "g1_inspire_articulation_root_probe",
            "--usd_path",
            "usd_path_source",
            "DEFAULT_USD_PATH_SUFFIX",
            "fix_root_link_true",
            "fix_root_link_false",
            "articulation_root_api_prims",
            "rigid_body_api_prims",
            "joint_prims_named_root_or_fixed",
            "enabled_fixed_joints_to_world",
            "candidate_root_links",
            "bad_root_joint_detected",
            "root_joint",
            "pelvis",
            "UsdPhysics.ArticulationRootAPI",
            "UsdPhysics.RigidBodyAPI",
            "smoke_result.json",
        ]
        for snippet in required_snippets:
            self.assertIn(snippet, source)

        forbidden_snippets = [
            "RemoveAPI",
            "PhysxMimicJointAPI",
            "Flatten()",
            "ArticulationRootAPI.Apply",
            "Export(",
        ]
        for snippet in forbidden_snippets:
            self.assertNotIn(snippet, source)

    def test_articulation_root_probe_script_has_importable_defaults(self):
        self.assertTrue(ROOT_PROBE_SCRIPT.exists(), f"missing smoke script: {ROOT_PROBE_SCRIPT}")
        assignments = _top_level_assignments(ROOT_PROBE_SCRIPT)

        self.assertEqual(assignments.get("DEFAULT_OUTPUT"), "smoke_result.json")
        self.assertEqual(assignments.get("DEFAULT_STEPS"), 5)
        self.assertEqual(assignments.get("DEFAULT_USD_PATH_SUFFIX"), "Robots/Unitree/G1/g1_29dof_inspire_hand.usd")
        self.assertIn("pelvis", assignments.get("CANDIDATE_ROOT_LINKS"))

    def test_27dof_mapping_script_contract(self):
        self.assertTrue(JOINT_MAPPING_SCRIPT.exists(), f"missing mapping script: {JOINT_MAPPING_SCRIPT}")
        source = JOINT_MAPPING_SCRIPT.read_text(encoding="utf-8")

        required_snippets = [
            "inspect_g1_inspire_27dof_mapping",
            "--usd_path",
            "--fix_root_link",
            "--disable_gravity",
            "JointNamesOrder",
            "mapping_table",
            "missing_dreamcontrol_joints",
            "extra_asset_joints",
            "R_middle_proximal",
            "right_hand_middle_0_link",
            "smoke_result.json",
        ]
        for snippet in required_snippets:
            self.assertIn(snippet, source)

        forbidden_snippets = [
            "RemoveAPI",
            "PhysxMimicJointAPI",
            "Flatten()",
            "ArticulationRootAPI.Apply",
            "Export(",
        ]
        for snippet in forbidden_snippets:
            self.assertNotIn(snippet, source)

    def test_wholebody_fk_script_contract(self):
        self.assertTrue(WHOLEBODY_FK_SCRIPT.exists(), f"missing FK script: {WHOLEBODY_FK_SCRIPT}")
        source = WHOLEBODY_FK_SCRIPT.read_text(encoding="utf-8")

        required_snippets = [
            "validate_g1_inspire_wholebody_fk",
            "--usd_path",
            "--bundle",
            "dreamcontrol_root_pos",
            "dreamcontrol_root_rot",
            "dreamcontrol_dof_pos",
            "dreamcontrol_brush_tip_ref",
            "dreamcontrol_brush_offset",
            "best_constant_offset",
            "best_link_after_constant_offset_recalibration",
            "JointNamesOrder",
            "R_middle_proximal",
        ]
        for snippet in required_snippets:
            self.assertIn(snippet, source)

        forbidden_snippets = [
            "RemoveAPI",
            "PhysxMimicJointAPI",
            "Flatten()",
            "ArticulationRootAPI.Apply",
            "Export(",
        ]
        for snippet in forbidden_snippets:
            self.assertNotIn(snippet, source)


if __name__ == "__main__":
    unittest.main()
