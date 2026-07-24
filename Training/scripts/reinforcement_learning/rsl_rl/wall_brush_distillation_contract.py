"""Shared public contract for horizontal/vertical wall-brush distillation."""

from __future__ import annotations


HORIZONTAL_MOTION_COUNT = 102
VERTICAL_MOTION_COUNT = 108
MIXED_MOTION_COUNT = HORIZONTAL_MOTION_COUNT + VERTICAL_MOTION_COUNT
TEACHER_OBSERVATION_DIM = 992
COMMAND_DIM = 2
STUDENT_OBSERVATION_DIM = TEACHER_OBSERVATION_DIM + COMMAND_DIM
ACTION_DIM = 27
NORMALIZATION_EPS = 1.0e-2

# Policy observation layout:
# 90 proprioception + 5 x 178 reference states + 10 task target + 2 phase + 2 command.
PROPRIOCEPTION_DIM = 90
REFERENCE_STATE_DIM = 178
REFERENCE_HORIZON_COUNT = 5
CURRENT_REFERENCE_END = PROPRIOCEPTION_DIM + REFERENCE_STATE_DIM
FUTURE_REFERENCES_END = PROPRIOCEPTION_DIM + REFERENCE_STATE_DIM * REFERENCE_HORIZON_COUNT
OBSERVATION_ABLATIONS = ("none", "no_direction_command", "no_future_references")


def observation_ablation_ranges(ablation: str) -> tuple[tuple[int, int], ...]:
    """Return half-open observation ranges that a publication ablation must ignore."""

    if ablation == "none":
        return ()
    if ablation == "no_direction_command":
        return ((TEACHER_OBSERVATION_DIM, STUDENT_OBSERVATION_DIM),)
    if ablation == "no_future_references":
        return ((CURRENT_REFERENCE_END, FUTURE_REFERENCES_END),)
    raise ValueError(f"unsupported observation ablation: {ablation!r}")


def teacher_axis_for_prior(prior_id: int) -> str:
    """Return the teacher axis assigned to a mixed-bundle prior id."""

    if not 0 <= prior_id < MIXED_MOTION_COUNT:
        raise ValueError(f"prior_id must be in [0, {MIXED_MOTION_COUNT}), got {prior_id}")
    return "horizontal" if prior_id < HORIZONTAL_MOTION_COUNT else "vertical"


def axis_one_hot(axis: str) -> tuple[float, float]:
    """Return the commanded observation suffix for a teacher axis."""

    if axis == "horizontal":
        return (1.0, 0.0)
    if axis == "vertical":
        return (0.0, 1.0)
    raise ValueError(f"unsupported wall-brush axis: {axis!r}")


def command_teacher_observation(observation, axis: str) -> tuple[float, ...]:
    """Append the explicit axis command to one teacher observation."""

    values = tuple(float(value) for value in observation)
    if len(values) != TEACHER_OBSERVATION_DIM:
        raise ValueError(
            f"teacher observation must be {TEACHER_OBSERVATION_DIM}D, got {len(values)}"
        )
    return values + axis_one_hot(axis)


def validate_teacher_dataset_metadata(metadata: dict, expected_axis: str) -> None:
    """Reject a teacher dataset that cannot be merged into the commanded student."""

    axis_one_hot(expected_axis)
    expected = {
        "axis": expected_axis,
        "observation_dim": STUDENT_OBSERVATION_DIM,
        "action_dim": ACTION_DIM,
        "motion_count": HORIZONTAL_MOTION_COUNT if expected_axis == "horizontal" else VERTICAL_MOTION_COUNT,
    }
    for key, value in expected.items():
        if metadata.get(key) != value:
            raise ValueError(f"teacher dataset {key} must be {value!r}, got {metadata.get(key)!r}")
    if int(metadata.get("sample_count", 0)) <= 0:
        raise ValueError("teacher dataset sample_count must be positive")


def validate_dagger_round_lineage(base_metadata: dict, round_index: int, axis: str) -> dict | None:
    """Return the parent DAgger record after enforcing contiguous round lineage."""

    axis_one_hot(axis)
    if round_index <= 0:
        raise ValueError("DAgger round_index must be positive")
    parent_dagger = base_metadata.get("dagger")
    if round_index == 1:
        if parent_dagger is not None:
            raise ValueError(f"{axis} round 1 must start from a non-DAgger teacher dataset")
        return None
    if not isinstance(parent_dagger, dict):
        raise ValueError(f"{axis} round {round_index} requires round {round_index - 1} lineage")
    parent_round = int(parent_dagger.get("round_index", -1))
    if parent_round != round_index - 1:
        raise ValueError(
            f"{axis} round lineage is discontinuous: parent={parent_round}, requested={round_index}"
        )
    return parent_dagger
