import importlib.util
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[3]
CONTRACT_FILE = (
    REPO_ROOT
    / "scripts"
    / "reinforcement_learning"
    / "rsl_rl"
    / "wall_brush_sequence_contract.py"
)


def _load_contract():
    spec = importlib.util.spec_from_file_location("wall_brush_sequence_contract", CONTRACT_FILE)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


class WallBrushSequenceContractTest(unittest.TestCase):
    def test_sequence_length_and_axis_routing_are_validated(self):
        contract = _load_contract()

        for sequence_length in range(1, 7):
            self.assertEqual(contract.validate_sequence_length(sequence_length), sequence_length)
        for invalid_length in (0, 7, -1, 1.5, True):
            with self.subTest(invalid_length=invalid_length):
                with self.assertRaises(ValueError):
                    contract.validate_sequence_length(invalid_length)

        self.assertEqual(contract.axis_from_horizontal_count(0, horizontal_count=3), "horizontal")
        self.assertEqual(contract.axis_from_horizontal_count(2, horizontal_count=3), "horizontal")
        self.assertEqual(contract.axis_from_horizontal_count(3, horizontal_count=3), "vertical")
        self.assertEqual(
            contract.axis_from_horizontal_count(5, horizontal_count=3, total_count=6),
            "vertical",
        )
        for args in ((-1, 3, None), (6, 3, 6), (0, -1, None), (0, 4, 3)):
            with self.subTest(args=args):
                with self.assertRaises(ValueError):
                    contract.axis_from_horizontal_count(
                        args[0], horizontal_count=args[1], total_count=args[2]
                    )

    def test_curriculum_progresses_from_single_strokes_to_five_or_six(self):
        contract = _load_contract()

        self.assertEqual(contract.CURRICULUM_STAGES, ((1,), (2,), (3,), (5, 6)))
        self.assertEqual(contract.curriculum_lengths_for_stage(1), (1,))
        self.assertEqual(contract.curriculum_lengths_for_stage(2), (2,))
        self.assertEqual(contract.curriculum_lengths_for_stage(3), (3,))
        self.assertEqual(contract.curriculum_lengths_for_stage(4), (5, 6))
        for invalid_stage in (0, 5, 1.5, True):
            with self.subTest(invalid_stage=invalid_stage):
                with self.assertRaises(ValueError):
                    contract.curriculum_lengths_for_stage(invalid_stage)

    def test_seeded_manifest_sampling_supports_horizontal_vertical_and_mixed_modes(self):
        contract = _load_contract()
        common = {
            "total_count": 12,
            "horizontal_count": 6,
            "sequence_length": 6,
            "seed": 23,
        }

        horizontal = contract.sample_sequence_manifest(mode="horizontal", **common)
        vertical = contract.sample_sequence_manifest(mode="vertical", **common)
        mixed = contract.sample_sequence_manifest(mode="mixed", **common)

        self.assertEqual(
            horizontal,
            contract.sample_sequence_manifest(mode="horizontal", **common),
        )
        self.assertEqual(vertical, contract.sample_sequence_manifest(mode="vertical", **common))
        self.assertEqual(mixed, contract.sample_sequence_manifest(mode="mixed", **common))
        self.assertEqual({item["axis"] for item in horizontal}, {"horizontal"})
        self.assertEqual({item["axis"] for item in vertical}, {"vertical"})
        self.assertEqual({item["axis"] for item in mixed}, {"horizontal", "vertical"})

        for manifest in (horizontal, vertical, mixed):
            self.assertEqual(
                [item["sequence_position"] for item in manifest],
                list(range(common["sequence_length"])),
            )
            self.assertEqual(len({item["prior_id"] for item in manifest}), len(manifest))
            for item in manifest:
                self.assertEqual(
                    item["axis"],
                    contract.axis_from_horizontal_count(
                        item["prior_id"],
                        horizontal_count=common["horizontal_count"],
                        total_count=common["total_count"],
                    ),
                )

        with self.assertRaises(ValueError):
            contract.sample_sequence_manifest(
                total_count=12,
                horizontal_count=6,
                sequence_length=1,
                mode="mixed",
                seed=23,
            )

    def test_handoff_gate_requires_every_segment_and_transition_to_pass(self):
        contract = _load_contract()

        self.assertTrue(contract.handoff_gate([True], []))
        self.assertTrue(contract.handoff_gate([True, True, True], [True, True]))
        self.assertFalse(contract.handoff_gate([True, False, True], [True, True]))
        self.assertFalse(contract.handoff_gate([True, True, True], [True, False]))
        with self.assertRaises(ValueError):
            contract.handoff_gate([True, True], [])
        with self.assertRaises(ValueError):
            contract.handoff_gate([True, 1], [True])

    def test_hard_case_difficulty_is_keyed_by_sequence_position_and_axis(self):
        contract = _load_contract()
        success_history = {
            (0, "horizontal"): [True, True, True],
            (0, "vertical"): [False, False, True],
            (5, "horizontal"): [False, True],
        }

        horizontal_at_zero = contract.hard_case_difficulty_score(
            0, "horizontal", success_history
        )
        vertical_at_zero = contract.hard_case_difficulty_score(0, "vertical", success_history)
        self.assertLess(horizontal_at_zero, vertical_at_zero)
        self.assertEqual(contract.hard_case_difficulty_score(1, "vertical", success_history), 0.5)
        self.assertEqual(
            contract.hard_case_difficulty_score(5, "horizontal", success_history),
            0.5,
        )
        with self.assertRaises(ValueError):
            contract.hard_case_difficulty_score(6, "horizontal", success_history)
        with self.assertRaises(ValueError):
            contract.hard_case_difficulty_score(0, "diagonal", success_history)

    def test_weighted_hard_case_sampling_never_treats_position_as_prior_id(self):
        contract = _load_contract()
        success_history = {
            (0, "horizontal"): [True, True, True],
            (0, "vertical"): [False, False, False],
        }
        weights = {
            key: contract.hard_case_difficulty_score(*key, success_history)
            for key in success_history
        }

        selected = contract.weighted_sample_hard_case(weights, seed=41)
        self.assertEqual(selected, (0, "vertical"))
        self.assertEqual(contract.weighted_sample_hard_case(weights, seed=41), selected)
        self.assertEqual(
            contract.weighted_sample_hard_case(dict(reversed(tuple(weights.items()))), seed=41),
            selected,
        )
        self.assertEqual(
            contract.axis_from_horizontal_count(selected[0], horizontal_count=3),
            "horizontal",
        )
        self.assertEqual(selected[1], "vertical")

        with self.assertRaises(ValueError):
            contract.weighted_sample_hard_case({0: 1.0}, seed=41)
        with self.assertRaises(ValueError):
            contract.weighted_sample_hard_case({(0, "horizontal"): -1.0}, seed=41)
        with self.assertRaises(ValueError):
            contract.weighted_sample_hard_case({(0, "horizontal"): 0.0}, seed=41)


if __name__ == "__main__":
    unittest.main()
