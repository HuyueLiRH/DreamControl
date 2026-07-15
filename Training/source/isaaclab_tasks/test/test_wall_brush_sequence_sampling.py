import importlib.util
import unittest
from pathlib import Path


SAMPLING_FILE = (
    Path(__file__).resolve().parents[1]
    / "isaaclab_tasks"
    / "utils"
    / "wall_brush_sequence_sampling.py"
)


def _load_sampling_module():
    spec = importlib.util.spec_from_file_location("wall_brush_sequence_sampling", SAMPLING_FILE)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


class WallBrushSequenceSamplingTest(unittest.TestCase):
    def test_runtime_sampler_uses_without_replacement_family_rankings(self):
        sampling = _load_sampling_module()
        source = SAMPLING_FILE.read_text(encoding="utf-8")

        self.assertEqual(
            sampling.validate_family_sampling_counts(
                batch_size=64,
                total_motion_count=210,
                horizontal_motion_count=102,
                sample_width=6,
            ),
            (102, 108),
        )
        self.assertIn("def sample_unique_family_motion_ids(", source)
        self.assertIn("torch.rand((batch_size, horizontal_size)", source)
        self.assertIn(".topk(sample_width, dim=1).indices", source)

    def test_sequence_task_calls_the_runtime_unique_sampler(self):
        task_file = (
            Path(__file__).resolve().parents[1]
            / "isaaclab_tasks"
            / "manager_based"
            / "interactive_motion_tracking"
            / "g1"
            / "motion_tracking_sequence_robust_wall_brush_env.py"
        )
        source = task_file.read_text(encoding="utf-8")

        self.assertIn("sample_unique_family_motion_ids(", source)
        self.assertNotIn(
            "torch.randint(0, horizontal_count, (count, MAX_SEQUENCE_STROKES)",
            source,
        )

    def test_runtime_family_sampling_rejects_an_undersized_family(self):
        sampling = _load_sampling_module()

        with self.assertRaises(ValueError):
            sampling.validate_family_sampling_counts(
                batch_size=1,
                total_motion_count=8,
                horizontal_motion_count=3,
                sample_width=4,
            )
        with self.assertRaises(ValueError):
            sampling.validate_family_sampling_counts(
                batch_size=0,
                total_motion_count=210,
                horizontal_motion_count=102,
                sample_width=6,
            )


if __name__ == "__main__":
    unittest.main()
