import importlib.util
import json
import sys
import tempfile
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
TRAINER_FILE = (
    REPO_ROOT
    / "scripts"
    / "reinforcement_learning"
    / "rsl_rl"
    / "train_wall_brush_distilled_student.py"
)
MATRIX_WRAPPER = REPO_ROOT / "scripts" / "workstation_run_mixed_wall_brush_publication_matrix.sh"
SUMMARY_SCRIPT = REPO_ROOT / "scripts" / "analysis" / "summarize_wall_brush_publication_matrix.py"
HELDOUT_BUILDER = REPO_ROOT / "scripts" / "build_mixed_wall_brush_heldout_suite.py"
SEQUENCE_BUILDER = REPO_ROOT / "scripts" / "analysis" / "build_wall_brush_random_sequence_suite.py"
SEQUENCE_SUMMARY = REPO_ROOT / "scripts" / "analysis" / "summarize_wall_brush_sequence_suite.py"
DAGGER_SCRIPT = (
    REPO_ROOT
    / "scripts"
    / "reinforcement_learning"
    / "rsl_rl"
    / "collect_wall_brush_dagger.py"
)
INTEGRITY_SCRIPT = REPO_ROOT / "scripts" / "analysis" / "publication_evidence_integrity.py"


def _load_contract():
    spec = importlib.util.spec_from_file_location("wall_brush_distillation_contract", CONTRACT_FILE)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _load_summary_module():
    sys.path.insert(0, str(SUMMARY_SCRIPT.parent))
    spec = importlib.util.spec_from_file_location("summarize_wall_brush_publication_matrix", SUMMARY_SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _load_integrity_module():
    spec = importlib.util.spec_from_file_location("publication_evidence_integrity", INTEGRITY_SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


class MixedWallBrushPublicationMatrixTest(unittest.TestCase):
    def test_observation_ablation_ranges_match_the_994d_contract(self):
        contract = _load_contract()

        self.assertEqual(contract.STUDENT_OBSERVATION_DIM, 994)
        self.assertEqual(contract.observation_ablation_ranges("none"), ())
        self.assertEqual(contract.observation_ablation_ranges("no_direction_command"), ((992, 994),))
        self.assertEqual(contract.observation_ablation_ranges("no_future_references"), ((268, 980),))

        with self.assertRaises(ValueError):
            contract.observation_ablation_ranges("unknown")

    def test_dagger_lineage_requires_contiguous_rounds(self):
        contract = _load_contract()

        self.assertIsNone(contract.validate_dagger_round_lineage({}, 1, "horizontal"))
        parent = {"round_index": 1, "collector_seed": 7}
        self.assertEqual(
            contract.validate_dagger_round_lineage({"dagger": parent}, 2, "vertical"),
            parent,
        )
        with self.assertRaises(ValueError):
            contract.validate_dagger_round_lineage({"dagger": parent}, 1, "horizontal")
        with self.assertRaises(ValueError):
            contract.validate_dagger_round_lineage({}, 2, "horizontal")
        with self.assertRaises(ValueError):
            contract.validate_dagger_round_lineage(
                {"dagger": {"round_index": 1}},
                3,
                "vertical",
            )

    def test_student_trainer_masks_features_and_records_the_ablation(self):
        source = TRAINER_FILE.read_text(encoding="utf-8")

        for snippet in [
            '"--observation_ablation"',
            '"--split_seed"',
            "observation_ablation_ranges",
            "apply_observation_ablation",
            "zero_masked_first_layer",
            '"train_seed": args.seed',
            '"split_seed": args.split_seed',
            '"observation_ablation": args.observation_ablation',
            '"masked_observation_ranges"',
        ]:
            self.assertIn(snippet, source)

    def test_publication_matrix_is_seeded_resumable_and_uses_controlled_ablations(self):
        self.assertTrue(MATRIX_WRAPPER.exists())
        source = MATRIX_WRAPPER.read_text(encoding="utf-8")

        for snippet in [
            'SEEDS="${SEEDS:-7 42 123}"',
            'SPLIT_SEED="${SPLIT_SEED:-42}"',
            'COLLECTION_SEED="${COLLECTION_SEED:-7}"',
            'EVAL_SEED="${EVAL_SEED:-7}"',
            "controlled_no_direction",
            "controlled_no_future",
            '"dataset_source": "full_same_seed_round1_dataset"',
            "round2",
            "train_wall_brush_distilled_student.py",
            "collect_wall_brush_dagger.py",
            "eval_wall_brush_policy_102prior.py",
            "--num_envs 210",
            "--num_steps 500",
            "env.observations.policy.enable_corruption=false",
            "TRAIN_DONE.json",
            "COLLECT_DONE.json",
            "EVAL_DONE.json",
            "manifest.json",
        ]:
            self.assertIn(snippet, source)
        self.assertIn('--split_seed "$SPLIT_SEED"', source)
        self.assertIn('--seed "$COLLECTION_SEED"', source)
        self.assertIn('--seed "$EVAL_SEED"', source)
        self.assertIn('shared_dataset="$OUTPUT_ROOT/full/seed_$seed/round1_dataset"', source)

    def test_manifest_and_stage_markers_reject_mixed_or_tampered_artifacts(self):
        integrity = _load_integrity_module()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest_path = root / "manifest.json"
            payload = {"experiment": "test", "seeds": [7, 42, 123]}
            manifest = integrity.write_or_validate_manifest(manifest_path, payload)
            self.assertEqual(integrity.write_or_validate_manifest(manifest_path, payload), manifest)
            with self.assertRaises(ValueError):
                integrity.write_or_validate_manifest(
                    manifest_path,
                    {"experiment": "test", "seeds": [7]},
                )

            output = root / "model.pt"
            output.write_bytes(b"checkpoint")
            marker = root / "TRAIN_DONE.json"
            integrity.write_stage_marker(
                marker,
                manifest["manifest_fingerprint"],
                "train:test",
                [],
                [output],
            )
            integrity.validate_stage_marker(
                marker,
                manifest["manifest_fingerprint"],
                "train:test",
                [],
                [output],
            )
            output.write_bytes(b"tampered")
            with self.assertRaises(ValueError):
                integrity.validate_stage_marker(
                    marker,
                    manifest["manifest_fingerprint"],
                    "train:test",
                    [],
                    [output],
                )

            stage_input = root / "dataset.pt"
            stage_input.write_bytes(b"dataset")
            output.write_bytes(b"checkpoint")
            integrity.write_stage_marker(
                marker,
                manifest["manifest_fingerprint"],
                "train:test",
                [stage_input],
                [output],
            )
            stage_input.write_bytes(b"changed dataset")
            with self.assertRaises(ValueError):
                integrity.validate_stage_marker(
                    marker,
                    manifest["manifest_fingerprint"],
                    "train:test",
                    [stage_input],
                    [output],
                )

    def test_dagger_records_round_lineage_and_base_dataset_checksums(self):
        source = DAGGER_SCRIPT.read_text(encoding="utf-8")

        for snippet in [
            '"--round_index"',
            "sha256_file",
            '"collector_seed"',
            '"round_index"',
            '"base_dataset_path"',
            '"base_dataset_sha256"',
            '"student_checkpoint_sha256"',
            '"horizontal_teacher_checkpoint_sha256"',
            '"vertical_teacher_checkpoint_sha256"',
            '"dagger_history"',
            '"parent_dagger"',
            "validate_dagger_round_lineage",
        ]:
            self.assertIn(snippet, source)

    def test_summary_script_reports_seed_statistics_and_ablation_identity(self):
        self.assertTrue(SUMMARY_SCRIPT.exists())
        source = SUMMARY_SCRIPT.read_text(encoding="utf-8")

        for snippet in [
            "statistics.mean",
            "statistics.stdev",
            "exact_mcnemar_pvalue",
            "paired_success_rows",
            "observation_ablation",
            "dreamcontrol_style_success_rate",
            "acceptance_target_pass_rate",
            "mean_active_action_delta_l2",
            "mean_brush_tip_jerk_mps3",
            "summary.csv",
            "summary.json",
            "paired_comparisons.csv",
        ]:
            self.assertIn(snippet, source)

        summary = _load_summary_module()
        self.assertEqual(summary.exact_mcnemar_pvalue(0, 0), 1.0)
        self.assertAlmostEqual(summary.exact_mcnemar_pvalue(0, 10), 0.001953125)
        self.assertEqual(summary.exact_mcnemar_pvalue(5, 5), 1.0)

    def test_paired_statistics_align_by_prior_id_and_reject_duplicates(self):
        summary = _load_summary_module()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first = root / "first.json"
            second = root / "second.json"
            first.write_text(
                json.dumps(
                    {
                        "per_prior": [
                            {"prior_id": 0, "n_successes": 1, "acceptance_target_pass": True},
                            {"prior_id": 1, "n_successes": 0, "acceptance_target_pass": False},
                        ]
                    }
                ),
                encoding="utf-8",
            )
            second.write_text(
                json.dumps(
                    {
                        "per_prior": [
                            {"prior_id": 1, "n_successes": 1, "acceptance_target_pass": True},
                            {"prior_id": 0, "n_successes": 1, "acceptance_target_pass": True},
                        ]
                    }
                ),
                encoding="utf-8",
            )
            rows = summary.paired_success_rows(first, second, "test", 7)
            broad = next(row for row in rows if row["metric"] == "broad_success")
            self.assertEqual(broad["first_only"], 0)
            self.assertEqual(broad["second_only"], 1)

            duplicate = {
                "per_prior": [
                    {"prior_id": 0, "n_successes": 1, "acceptance_target_pass": True},
                    {"prior_id": 0, "n_successes": 0, "acceptance_target_pass": False},
                ]
            }
            first.write_text(json.dumps(duplicate), encoding="utf-8")
            with self.assertRaises(ValueError):
                summary.paired_success_rows(first, second, "test", 7)

    def test_heldout_suite_is_reproducible_and_explicitly_interpolated(self):
        self.assertTrue(HELDOUT_BUILDER.exists())
        source = HELDOUT_BUILDER.read_text(encoding="utf-8")

        for snippet in [
            '"--count_per_axis"',
            '"--seed"',
            "_corner_weights",
            "max_corner_weight",
            '"heldout_protocol"',
            '"target_parameter_interpolation"',
            '"heldout_source_weights"',
            '"heldout_source_path"',
            '"heldout_source_sha256"',
        ]:
            self.assertIn(snippet, source)

    def test_sequence_suite_uses_complete_chains_as_the_statistical_unit(self):
        self.assertTrue(SEQUENCE_BUILDER.exists())
        source = SEQUENCE_BUILDER.read_text(encoding="utf-8")
        for pattern in ["HHH", "VVV", "HVH", "VHV", "HVHVHV", "random6"]:
            self.assertIn(f'"{pattern}"', source)
        self.assertIn('"sequence_count"', source)
        self.assertIn('"statistical_unit": "complete_sequence"', source)

        self.assertTrue(SEQUENCE_SUMMARY.exists())
        summary_source = SEQUENCE_SUMMARY.read_text(encoding="utf-8")
        for snippet in [
            "strict_direct_chain_success",
            "direct_chain_success",
            "first_action_jump_l2",
            "handoff_physical_reset_count",
            "statistics.mean",
            "summary.csv",
            "summary.json",
        ]:
            self.assertIn(snippet, summary_source)


if __name__ == "__main__":
    unittest.main()
