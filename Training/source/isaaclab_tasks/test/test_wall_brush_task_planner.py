import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


TRAINING_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(TRAINING_ROOT / "scripts"))

HORIZONTAL_MANIFEST = (
    TRAINING_ROOT
    / "checkpoints"
    / "wall_brush"
    / "velocitymatched_accepted102"
    / "accepted102_prior_manifest.json"
)
VERTICAL_MANIFEST = (
    TRAINING_ROOT
    / "checkpoints"
    / "wall_brush"
    / "velocitymatched_vertical108"
    / "vertical108_prior_manifest.json"
)
EVAL_SCRIPT = TRAINING_ROOT / "scripts" / "reinforcement_learning" / "rsl_rl" / "eval_wall_brush_policy_102prior.py"
PLAY_SCRIPT = TRAINING_ROOT / "scripts" / "reinforcement_learning" / "rsl_rl" / "play_wall_brush_fixed_view.py"
CHAIN_SCRIPT = TRAINING_ROOT / "scripts" / "reinforcement_learning" / "rsl_rl" / "eval_wall_brush_policy_chain.py"

from wall_brush_task_planner import (
    PriorMatchError,
    RectangleRegion,
    StrokeCommand,
    build_continuous_execution_audit,
    build_continuous_video_spec,
    build_plan,
    build_execution_report,
    assess_transition_readiness,
    dry_run_dispatch,
    match_prior,
    measure_coverage,
    plan_region,
    parse_prior_ids,
    render_plan_svg,
    resolve_body_index,
    select_expert,
)
from wall_brush_task_planner import build_prior_manifest_from_arrays


class StrokeCommandContractTest(unittest.TestCase):
    def test_command_serializes_planned_and_matched_geometry(self):
        command = StrokeCommand(
            stroke_id="stroke-000",
            region_id="panel-a",
            axis="horizontal",
            wall_x=0.45,
            start_yz=(-0.15, 0.84),
            end_yz=(0.0, 0.84),
            brush_width=0.04,
            overlap=0.0,
            matched_prior_id=17,
            matched_prior_name="y0p84_xm0p075_w0p15_z0p45",
            matched_wall_x=0.45,
            matched_start_yz=(-0.15, 0.84),
            matched_end_yz=(0.0, 0.84),
            checkpoint="Training/checkpoints/wall_brush/velocitymatched_accepted102/model_19999.pt",
            task_id=(
                "Isaac-Motion-Tracking-Wall-Brush-NoWallCollision-DreamControl-"
                "KimodoFingertipVelocityMatchedAntiJitter-v0"
            ),
            prior_file=(
                "/project/huyue/src/TrajGen/sample/Wall_Brush_102_Accepted_20260625/"
                "wall_brush_102_prior_references_dreamcontrol_staged250_visual_source_v1.npz"
            ),
        )

        payload = command.to_dict()

        self.assertEqual(payload["axis"], "horizontal")
        self.assertEqual(payload["start_yz"], [-0.15, 0.84])
        self.assertEqual(payload["matched_prior_id"], 17)
        self.assertEqual(payload["matched_start_yz"], [-0.15, 0.84])
        json.dumps(payload)


class PriorMatcherTest(unittest.TestCase):
    def test_matches_nearest_prior_from_the_selected_axis_only(self):
        priors = [
            {
                "prior_id": 3,
                "name": "horizontal-near",
                "axis": "horizontal",
                "wall_x": 0.45,
                "start_yz": [-0.15, 0.84],
                "end_yz": [0.0, 0.84],
            },
            {
                "prior_id": 4,
                "name": "horizontal-far",
                "axis": "horizontal",
                "wall_x": 0.49,
                "start_yz": [-0.06, 0.88],
                "end_yz": [0.09, 0.88],
            },
            {
                "prior_id": 5,
                "name": "vertical-same-center",
                "axis": "vertical",
                "wall_x": 0.45,
                "start_yz": [-0.075, 0.72],
                "end_yz": [-0.075, 0.96],
            },
        ]

        match = match_prior(
            axis="horizontal",
            wall_x=0.451,
            start_yz=(-0.149, 0.841),
            end_yz=(0.001, 0.841),
            priors=priors,
            tolerance_m=0.025,
        )

        self.assertEqual(match["prior_id"], 3)

    def test_rejects_an_unreachable_segment_instead_of_silently_snapping(self):
        priors = [
            {
                "prior_id": 3,
                "name": "only-prior",
                "axis": "horizontal",
                "wall_x": 0.45,
                "start_yz": [-0.15, 0.84],
                "end_yz": [0.0, 0.84],
            }
        ]

        with self.assertRaisesRegex(PriorMatchError, "no horizontal prior matches"):
            match_prior(
                axis="horizontal",
                wall_x=0.60,
                start_yz=(-0.15, 1.30),
                end_yz=(0.0, 1.30),
                priors=priors,
                tolerance_m=0.025,
            )

    def test_parses_an_explicit_single_prior_for_deterministic_execution(self):
        self.assertEqual(parse_prior_ids("48", num_envs=1, total_motions=102), [48])
        self.assertEqual(parse_prior_ids("", num_envs=3, total_motions=102), [0, 1, 2])
        with self.assertRaisesRegex(ValueError, "exactly 1 prior id"):
            parse_prior_ids("48,49", num_envs=1, total_motions=102)


class PriorManifestTest(unittest.TestCase):
    def test_recovers_dreamcontrol_wall_geometry_and_patch_parameters(self):
        arrays = {
            "names": ["y0p84_xm0p075_w0p15_z0p45"],
            "patch_param_names": [
                "height_y",
                "center_x",
                "width_x",
                "wall_z",
                "brush_offset_z",
                "constraint_z",
            ],
            "patch_params": [[0.84, -0.075, 0.15, 0.45, 0.17, 0.28]],
            "constraint_frames": [[100, 140, 179]],
            "dreamcontrol_true_wall_points": [
                [[0.45, -0.15, 0.84], [0.45, -0.075, 0.84], [0.45, 0.0, 0.84]]
            ],
            "stage_frame_names": ["stand_prefix", "approach", "active_stroke", "recover", "stand_suffix"],
            "stage_frame_ranges": [[0, 49], [50, 99], [100, 179], [180, 219], [220, 249]],
            "fps": 25.0,
            "control_fps": 50.0,
            "control_steps_per_episode": 500,
        }

        manifest = build_prior_manifest_from_arrays(
            arrays,
            axis="horizontal",
            source_npz="horizontal.npz",
        )

        self.assertEqual(manifest["prior_count"], 1)
        prior = manifest["priors"][0]
        self.assertEqual(prior["start_yz"], [-0.15, 0.84])
        self.assertEqual(prior["end_yz"], [0.0, 0.84])
        self.assertAlmostEqual(prior["stroke_span_m"], 0.15)
        self.assertEqual(prior["direction"], "left_to_right")
        self.assertEqual(prior["patch_params"]["wall_z"], 0.45)
        self.assertEqual(manifest["active_stroke_frame_range"], [100, 179])

    def test_packaged_real_manifests_preserve_every_prior_id_and_axis(self):
        horizontal = json.loads(HORIZONTAL_MANIFEST.read_text(encoding="utf-8"))
        vertical = json.loads(VERTICAL_MANIFEST.read_text(encoding="utf-8"))

        self.assertEqual(horizontal["prior_count"], 102)
        self.assertEqual(vertical["prior_count"], 108)
        self.assertEqual([row["prior_id"] for row in horizontal["priors"]], list(range(102)))
        self.assertEqual([row["prior_id"] for row in vertical["priors"]], list(range(108)))
        self.assertEqual({row["axis"] for row in horizontal["priors"]}, {"horizontal"})
        self.assertEqual({row["direction"] for row in vertical["priors"]}, {"bottom_to_top"})
        self.assertEqual(horizontal["priors"][0]["start_yz"], [-0.06, 0.84])
        self.assertEqual(vertical["priors"][107]["end_yz"], [-0.075, 1.16])
        self.assertEqual(len(horizontal["source_npz_sha256"]), 64)
        self.assertEqual(len(vertical["source_npz_sha256"]), 64)


class ExpertSelectorTest(unittest.TestCase):
    def test_selects_the_validated_checkpoint_and_task_for_each_axis(self):
        horizontal = select_expert("horizontal")
        vertical = select_expert("vertical")

        self.assertTrue(horizontal.checkpoint.endswith("velocitymatched_accepted102/model_19999.pt"))
        self.assertIn("Wall-Brush-NoWallCollision", horizontal.task_id)
        self.assertTrue(vertical.checkpoint.endswith("velocitymatched_vertical108/model_29998.pt"))
        self.assertIn("Vertical-Wall-Brush-NoWallCollision", vertical.task_id)
        self.assertNotEqual(horizontal.task_id, vertical.task_id)


class CoveragePlannerTest(unittest.TestCase):
    def test_rasterizes_a_horizontal_region_from_the_requested_start_side(self):
        region = RectangleRegion(
            region_id="panel-a",
            wall_x=0.45,
            y_min=-0.17,
            y_max=0.02,
            z_min=0.82,
            z_max=0.90,
            brush_width=0.04,
            overlap=0.0,
            orientation="horizontal",
            start_side="bottom",
        )
        priors = [
            {
                "prior_id": prior_id,
                "name": f"row-{height:.2f}",
                "axis": "horizontal",
                "wall_x": 0.45,
                "start_yz": [-0.15, height],
                "end_yz": [0.0, height],
                "stroke_span_m": 0.15,
            }
            for prior_id, height in enumerate([0.84, 0.88])
        ]

        commands = plan_region(region, priors=priors, tolerance_m=0.001)

        self.assertEqual(len(commands), 2)
        self.assertEqual([command.matched_prior_id for command in commands], [0, 1])
        self.assertEqual(commands[0].start_yz, (-0.15, 0.84))
        self.assertEqual(commands[1].end_yz, (0.0, 0.88))
        self.assertTrue(commands[0].checkpoint.endswith("model_19999.pt"))

        coverage = measure_coverage([region], commands, resolution_m=0.002)
        self.assertAlmostEqual(coverage["coverage_ratio"], 1.0)
        self.assertAlmostEqual(coverage["outside_target_area_m2"], 0.0, places=6)

    def test_rejects_inverted_or_degenerate_region_bounds(self):
        with self.assertRaisesRegex(ValueError, "y_min must be smaller than y_max"):
            RectangleRegion(
                region_id="bad-panel",
                wall_x=0.45,
                y_min=0.10,
                y_max=-0.10,
                z_min=0.80,
                z_max=1.00,
                brush_width=0.04,
                overlap=0.1,
                orientation="horizontal",
                start_side="bottom",
            )

    def test_builds_one_ordered_plan_with_both_validated_experts(self):
        regions = [
            RectangleRegion(
                region_id="horizontal-panel",
                wall_x=0.45,
                y_min=-0.17,
                y_max=0.02,
                z_min=0.82,
                z_max=0.86,
                brush_width=0.04,
                overlap=0.0,
                orientation="horizontal",
                start_side="bottom",
            ),
            RectangleRegion(
                region_id="vertical-panel",
                wall_x=0.45,
                y_min=0.05,
                y_max=0.09,
                z_min=0.70,
                z_max=0.98,
                brush_width=0.04,
                overlap=0.0,
                orientation="vertical",
                start_side="left",
            ),
        ]
        catalogs = {
            "horizontal": [
                {
                    "prior_id": 7,
                    "name": "horizontal",
                    "axis": "horizontal",
                    "wall_x": 0.45,
                    "start_yz": [-0.15, 0.84],
                    "end_yz": [0.0, 0.84],
                    "stroke_span_m": 0.15,
                }
            ],
            "vertical": [
                {
                    "prior_id": 8,
                    "name": "vertical",
                    "axis": "vertical",
                    "wall_x": 0.45,
                    "start_yz": [0.07, 0.72],
                    "end_yz": [0.07, 0.96],
                    "stroke_span_m": 0.24,
                }
            ],
        }

        plan = build_plan(regions, catalogs=catalogs, tolerance_m=0.001)

        self.assertEqual([stroke["stroke_id"] for stroke in plan["strokes"]], ["stroke-000", "stroke-001"])
        self.assertEqual([stroke["axis"] for stroke in plan["strokes"]], ["horizontal", "vertical"])
        self.assertEqual(plan["coverage"]["coverage_ratio"], 1.0)
        self.assertEqual(plan["expert_axes"], ["horizontal", "vertical"])

    def test_transition_gate_requires_stand_reposition_for_incompatible_terminal_state(self):
        report = assess_transition_readiness(
            {
                "root_height_m": 0.78,
                "torso_upright_deg": 9.0,
                "root_position_error_to_next_start_m": 0.16,
                "root_orientation_error_to_next_start_deg": 8.0,
                "mean_joint_error_to_next_start_rad": 0.42,
                "brush_tip_error_to_next_start_m": 0.10,
            }
        )

        self.assertFalse(report["ready_for_direct_chain"])
        self.assertEqual(report["recommended_transition"], "stand_reposition")
        self.assertIn("root_position_error_to_next_start_m", report["failed_checks"])
        self.assertIn("mean_joint_error_to_next_start_rad", report["failed_checks"])


class DryRunDispatcherTest(unittest.TestCase):
    def test_resolves_task_checkpoint_prior_file_and_prior_id_without_launching_isaac(self):
        expert = select_expert("horizontal")
        catalog = {
            "horizontal": [
                {
                    "prior_id": 7,
                    "name": "horizontal",
                    "axis": "horizontal",
                    "wall_x": 0.45,
                    "start_yz": [-0.15, 0.84],
                    "end_yz": [0.0, 0.84],
                    "stroke_span_m": 0.15,
                }
            ]
        }
        command = StrokeCommand(
            stroke_id="stroke-000",
            region_id="panel",
            axis="horizontal",
            wall_x=0.45,
            start_yz=(-0.15, 0.84),
            end_yz=(0.0, 0.84),
            brush_width=0.04,
            overlap=0.0,
            matched_prior_id=7,
            matched_prior_name="horizontal",
            matched_wall_x=0.45,
            matched_start_yz=(-0.15, 0.84),
            matched_end_yz=(0.0, 0.84),
            checkpoint=expert.checkpoint,
            task_id=expert.task_id,
            prior_file=expert.prior_file,
        )
        with tempfile.TemporaryDirectory() as tmp:
            repo_root = Path(tmp)
            checkpoint = str(repo_root / expert.checkpoint)
            existing_paths = {checkpoint, expert.prior_file}

            report = dry_run_dispatch(
                {"strokes": [command.to_dict()]},
                catalogs=catalog,
                repo_root=repo_root,
                registered_task_ids={expert.task_id},
                path_exists=existing_paths.__contains__,
            )

        self.assertEqual(report["ready_count"], 1)
        self.assertEqual(report["error_count"], 0)
        self.assertEqual(report["strokes"][0]["status"], "ready")

    def test_renders_order_orientation_prior_id_and_coverage_to_svg(self):
        plan = {
            "regions": [
                {
                    "region_id": "panel",
                    "y_min": -0.17,
                    "y_max": 0.02,
                    "z_min": 0.82,
                    "z_max": 0.86,
                }
            ],
            "strokes": [
                {
                    "stroke_id": "stroke-000",
                    "axis": "horizontal",
                    "matched_prior_id": 7,
                    "matched_start_yz": [-0.15, 0.84],
                    "matched_end_yz": [0.0, 0.84],
                }
            ],
            "coverage": {"coverage_ratio": 0.975},
        }
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "coverage.svg"
            render_plan_svg(plan, output)
            source = output.read_text(encoding="utf-8")

        self.assertIn("<svg", source)
        self.assertIn("stroke-000 H prior 7", source)
        self.assertIn("97.50%", source)

    def test_merges_per_prior_metrics_back_onto_each_planned_stroke(self):
        expert = select_expert("horizontal")
        plan = {
            "coverage": {"coverage_ratio": 0.98},
            "strokes": [
                {
                    "stroke_id": "stroke-000",
                    "axis": "horizontal",
                    "matched_prior_id": 7,
                    "matched_prior_name": "horizontal",
                    "task_id": expert.task_id,
                    "checkpoint": expert.checkpoint,
                }
            ],
        }
        eval_payload = {
            "summary": {
                "total_wall_contact_terminations": 0,
                "total_self_collision_terminations": 0,
                "total_torso_below_terminations": 0,
                "total_torso_angle_terminations": 0,
            },
            "per_prior": [
                {
                    "prior_id": 7,
                    "survived": True,
                    "training_milestone_pass": True,
                    "acceptance_target_pass": False,
                    "row_coverage": 0.91,
                    "wall_contact_termination_count": 0,
                    "self_collision_termination_count": 0,
                    "torso_below_termination_count": 0,
                    "torso_angle_termination_count": 0,
                }
            ],
        }

        report = build_execution_report(plan, evals_by_axis={"horizontal": eval_payload})

        self.assertEqual(report["summary"]["stroke_success_count"], 1)
        self.assertEqual(report["summary"]["strict_target_count"], 0)
        self.assertEqual(report["per_stroke"][0]["stroke_id"], "stroke-000")
        self.assertEqual(report["per_stroke"][0]["failure_reasons"], ["strict_target_failed"])

    def test_execution_report_never_counts_a_non_surviving_stroke_as_success(self):
        expert = select_expert("horizontal")
        plan = {
            "strokes": [
                {
                    "stroke_id": "stroke-000",
                    "axis": "horizontal",
                    "matched_prior_id": 7,
                    "task_id": expert.task_id,
                    "checkpoint": expert.checkpoint,
                }
            ]
        }
        evaluation = {
            "per_prior": [
                {
                    "prior_id": 7,
                    "survived": False,
                    "training_milestone_pass": True,
                    "acceptance_target_pass": True,
                }
            ]
        }

        report = build_execution_report(plan, evals_by_axis={"horizontal": evaluation})

        self.assertEqual(report["summary"]["stroke_success_count"], 0)
        self.assertFalse(report["summary"]["overall_pass"])
        self.assertIn("did_not_survive", report["per_stroke"][0]["failure_reasons"])

    def test_execution_report_promotes_no_reset_video_audit_to_acceptance_summary(self):
        chain = {
            "diagnostic": "two_expert_no_physical_reset_chain",
            "segments": [
                {"axis": "horizontal", "source_prior_id": 48, "segment_success": True},
                {"axis": "vertical", "source_prior_id": 16, "segment_success": True},
            ],
            "transition": {"physical_state_preserved": True},
            "direct_chain_success": True,
            "requires_transition_controller": False,
            "recommended_transition": "direct",
            "continuous_execution_audit": {
                "continuous_no_reset_between_strokes": True,
                "single_continuous_video": True,
                "acceptance_pass": True,
            },
            "video": {"files": ["continuous.mp4"]},
        }

        report = build_execution_report(
            {"coverage": {"coverage_ratio": 1.0}, "strokes": []},
            evals_by_axis={},
            chain_reports=[chain],
        )

        self.assertEqual(report["summary"]["continuous_no_reset_acceptance_count"], 1)
        self.assertTrue(
            report["continuity_diagnostics"][0]["continuous_execution_audit"][
                "acceptance_pass"
            ]
        )
        self.assertEqual(
            report["continuity_diagnostics"][0]["video"]["files"], ["continuous.mp4"]
        )

    def test_continuous_audit_requires_one_initial_reset_no_handoff_reset_and_one_video(self):
        audit = build_continuous_execution_audit(
            segments=[{"segment_success": True}, {"segment_success": True}],
            transition={
                "physical_state_preserved": True,
                "reference_clock_reset": True,
                "state_delta": {
                    "root_position_max_abs_m": 0.0,
                    "root_quaternion_max_abs": 0.0,
                    "joint_position_max_abs_rad": 0.0,
                },
            },
            initial_physical_reset_count=1,
            video_files=["continuous.mp4"],
        )

        self.assertTrue(audit["continuous_no_reset_between_strokes"])
        self.assertEqual(audit["total_physical_reset_count"], 1)
        self.assertEqual(audit["handoff_physical_reset_count"], 0)
        self.assertTrue(audit["single_continuous_video"])
        self.assertTrue(audit["acceptance_pass"])

    def test_continuous_video_spec_records_both_segments_in_one_clip(self):
        spec = build_continuous_video_spec(
            video_folder="/tmp/continuous",
            video_name="h48_to_v16_no_reset",
            steps_per_segment=499,
            segment_count=2,
        )

        self.assertEqual(spec["video_length"], 998)
        self.assertEqual(spec["step_trigger_step"], 0)
        self.assertEqual(spec["expected_video_count"], 1)
        self.assertEqual(spec["name_prefix"], "h48_to_v16_no_reset")


class PlannerCliTest(unittest.TestCase):
    def test_plan_command_writes_deterministic_json_and_svg(self):
        config = {
            "schema_version": 1,
            "match_tolerance_m": 0.001,
            "coverage_resolution_m": 0.002,
            "minimum_coverage_ratio": 0.95,
            "regions": [
                {
                    "region_id": "panel",
                    "wall_x": 0.45,
                    "y_min": -0.17,
                    "y_max": 0.02,
                    "z_min": 0.82,
                    "z_max": 0.86,
                    "brush_width": 0.04,
                    "overlap": 0.0,
                    "orientation": "horizontal",
                    "start_side": "bottom",
                }
            ],
        }
        manifest = {
            "priors": [
                {
                    "prior_id": 7,
                    "name": "horizontal",
                    "axis": "horizontal",
                    "wall_x": 0.45,
                    "start_yz": [-0.15, 0.84],
                    "end_yz": [0.0, 0.84],
                    "stroke_span_m": 0.15,
                }
            ]
        }
        script = TRAINING_ROOT / "scripts" / "wall_brush_task_planner.py"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config_path = root / "config.json"
            manifest_path = root / "horizontal.json"
            output_path = root / "plan.json"
            svg_path = root / "coverage.svg"
            config_path.write_text(json.dumps(config), encoding="utf-8")
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

            subprocess.run(
                [
                    sys.executable,
                    str(script),
                    "plan",
                    "--input",
                    str(config_path),
                    "--horizontal-manifest",
                    str(manifest_path),
                    "--output",
                    str(output_path),
                    "--svg",
                    str(svg_path),
                ],
                check=True,
                capture_output=True,
                text=True,
            )

            plan = json.loads(output_path.read_text(encoding="utf-8"))
            self.assertTrue(svg_path.exists())
        self.assertEqual(plan["strokes"][0]["matched_prior_id"], 7)
        self.assertEqual(plan["coverage"]["coverage_ratio"], 1.0)

    def test_report_command_writes_per_stroke_acceptance_json(self):
        expert = select_expert("horizontal")
        plan = {
            "coverage": {"coverage_ratio": 1.0},
            "strokes": [
                {
                    "stroke_id": "stroke-000",
                    "region_id": "panel",
                    "axis": "horizontal",
                    "matched_prior_id": 7,
                    "matched_prior_name": "horizontal",
                    "task_id": expert.task_id,
                    "checkpoint": expert.checkpoint,
                }
            ],
        }
        evaluation = {
            "per_prior": [
                {
                    "prior_id": 7,
                    "survived": True,
                    "training_milestone_pass": True,
                    "acceptance_target_pass": True,
                }
            ]
        }
        script = TRAINING_ROOT / "scripts" / "wall_brush_task_planner.py"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            plan_path = root / "plan.json"
            eval_path = root / "horizontal_eval.json"
            output_path = root / "report.json"
            plan_path.write_text(json.dumps(plan), encoding="utf-8")
            eval_path.write_text(json.dumps(evaluation), encoding="utf-8")

            subprocess.run(
                [
                    sys.executable,
                    str(script),
                    "report",
                    "--plan",
                    str(plan_path),
                    "--horizontal-eval",
                    str(eval_path),
                    "--video",
                    "horizontal=horizontal.mp4",
                    "--output",
                    str(output_path),
                ],
                check=True,
                capture_output=True,
                text=True,
            )

            report = json.loads(output_path.read_text(encoding="utf-8"))
        self.assertTrue(report["summary"]["overall_pass"])
        self.assertEqual(report["per_stroke"][0]["prior_id"], 7)
        self.assertEqual(report["videos"]["horizontal"], "horizontal.mp4")

    def test_eval_entrypoint_uses_explicit_prior_ids_for_single_stroke_dispatch(self):
        source = EVAL_SCRIPT.read_text(encoding="utf-8")
        self.assertIn('parser.add_argument("--prior_ids"', source)
        self.assertIn("parse_prior_ids(args_cli.prior_ids", source)

    def test_marker_resolves_the_configured_link_on_the_corrected_kimodo_asset(self):
        body_names = ["pelvis", "right_wrist_yaw_link", "right_rubber_hand"]
        self.assertEqual(resolve_body_index(body_names, "right_wrist_yaw_link"), 1)
        with self.assertRaisesRegex(ValueError, "brush link 'right_hand_middle_0_link' is absent"):
            resolve_body_index(body_names, "right_hand_middle_0_link")

    def test_video_marker_uses_the_calibrated_link_local_fingertip(self):
        source = PLAY_SCRIPT.read_text(encoding="utf-8")
        self.assertIn('parser.add_argument("--brush_link"', source)
        self.assertIn('default="right_wrist_yaw_link"', source)
        self.assertIn("resolve_body_index(asset.body_names, args_cli.brush_link)", source)
        self.assertIn("math_utils.quat_apply", source)

    def test_chain_diagnostic_measures_physical_state_and_records_one_continuous_clip(self):
        source = CHAIN_SCRIPT.read_text(encoding="utf-8")
        self.assertIn("def _switch_prior_without_reset(", source)
        self.assertIn('"physical_state_preserved": physical_state_preserved', source)
        self.assertIn('"state_delta": state_delta', source)
        self.assertIn('parser.add_argument("--video"', source)
        self.assertIn("build_continuous_execution_audit(", source)
        self.assertIn("assess_transition_readiness", source)
        self.assertIn('transition["readiness"]["ready_for_direct_chain"]', source)
        self.assertIn('"segment_success"', source)


if __name__ == "__main__":
    unittest.main()
