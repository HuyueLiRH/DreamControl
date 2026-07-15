"""Pure-Python contract for robust wall-brush sequence training."""

from __future__ import annotations

import math
import random
from collections.abc import Iterable, Mapping


MIN_SEQUENCE_LENGTH = 1
MAX_SEQUENCE_LENGTH = 6
HORIZONTAL_AXIS = "horizontal"
VERTICAL_AXIS = "vertical"
CURRICULUM_STAGES = ((1,), (2,), (3,), (5, 6))

HardCaseKey = tuple[int, str]
SuccessHistory = Mapping[HardCaseKey, Iterable[bool]]
DifficultyWeights = Mapping[HardCaseKey, float]

__all__ = [
    "CURRICULUM_STAGES",
    "DifficultyWeights",
    "HORIZONTAL_AXIS",
    "HardCaseKey",
    "MAX_SEQUENCE_LENGTH",
    "MIN_SEQUENCE_LENGTH",
    "SuccessHistory",
    "VERTICAL_AXIS",
    "axis_from_horizontal_count",
    "curriculum_lengths_for_stage",
    "handoff_gate",
    "hard_case_difficulty_score",
    "sample_sequence_manifest",
    "validate_sequence_length",
    "weighted_sample_hard_case",
]


def _require_int(name: str, value: int) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    return value


def validate_sequence_length(sequence_length: int) -> int:
    """Return a valid wall-brush sequence length in the inclusive range 1..6."""

    value = _require_int("sequence_length", sequence_length)
    if not MIN_SEQUENCE_LENGTH <= value <= MAX_SEQUENCE_LENGTH:
        raise ValueError(
            f"sequence_length must be in [{MIN_SEQUENCE_LENGTH}, {MAX_SEQUENCE_LENGTH}], got {value}"
        )
    return value


def curriculum_lengths_for_stage(stage: int) -> tuple[int, ...]:
    """Return the sequence lengths enabled by one-based curriculum stage."""

    stage = _require_int("stage", stage)
    if not 1 <= stage <= len(CURRICULUM_STAGES):
        raise ValueError(f"stage must be in [1, {len(CURRICULUM_STAGES)}], got {stage}")
    return CURRICULUM_STAGES[stage - 1]


def axis_from_horizontal_count(
    prior_id: int,
    horizontal_count: int,
    total_count: int | None = None,
) -> str:
    """Classify a real prior id using the horizontal prefix size."""

    prior_id = _require_int("prior_id", prior_id)
    horizontal_count = _require_int("horizontal_count", horizontal_count)
    if prior_id < 0:
        raise ValueError(f"prior_id must be non-negative, got {prior_id}")
    if horizontal_count < 0:
        raise ValueError(f"horizontal_count must be non-negative, got {horizontal_count}")

    if total_count is not None:
        total_count = _require_int("total_count", total_count)
        if total_count < 0:
            raise ValueError(f"total_count must be non-negative, got {total_count}")
        if horizontal_count > total_count:
            raise ValueError(
                f"horizontal_count must not exceed total_count, got {horizontal_count} > {total_count}"
            )
        if prior_id >= total_count:
            raise ValueError(f"prior_id must be in [0, {total_count}), got {prior_id}")

    return HORIZONTAL_AXIS if prior_id < horizontal_count else VERTICAL_AXIS


def sample_sequence_manifest(
    total_count: int,
    horizontal_count: int,
    sequence_length: int,
    mode: str,
    seed: int,
) -> tuple[dict[str, int | str], ...]:
    """Sample a deterministic, duplicate-free sequence manifest."""

    total_count = _require_int("total_count", total_count)
    horizontal_count = _require_int("horizontal_count", horizontal_count)
    sequence_length = validate_sequence_length(sequence_length)
    seed = _require_int("seed", seed)
    if total_count <= 0:
        raise ValueError(f"total_count must be positive, got {total_count}")
    if not 0 <= horizontal_count <= total_count:
        raise ValueError(
            f"horizontal_count must be in [0, {total_count}], got {horizontal_count}"
        )
    if mode not in (HORIZONTAL_AXIS, VERTICAL_AXIS, "mixed"):
        raise ValueError(f"unsupported sequence sampling mode: {mode!r}")

    pools = {
        HORIZONTAL_AXIS: list(range(horizontal_count)),
        VERTICAL_AXIS: list(range(horizontal_count, total_count)),
    }
    rng = random.Random(seed)

    if mode in (HORIZONTAL_AXIS, VERTICAL_AXIS):
        pool = pools[mode]
        if len(pool) < sequence_length:
            raise ValueError(
                f"{mode} mode needs {sequence_length} unique priors, only {len(pool)} available"
            )
        prior_ids = rng.sample(pool, sequence_length)
        axes = [mode] * sequence_length
    else:
        if sequence_length < 2:
            raise ValueError("mixed mode requires a sequence length of at least 2")
        if not pools[HORIZONTAL_AXIS] or not pools[VERTICAL_AXIS]:
            raise ValueError("mixed mode requires at least one horizontal and one vertical prior")
        if total_count < sequence_length:
            raise ValueError(
                f"mixed mode needs {sequence_length} unique priors, only {total_count} available"
            )

        prior_ids = []
        axes = []
        required_axes = {HORIZONTAL_AXIS, VERTICAL_AXIS}
        for sequence_position in range(sequence_length):
            available_axes = [axis for axis in (HORIZONTAL_AXIS, VERTICAL_AXIS) if pools[axis]]
            missing_axes = required_axes.difference(axes)
            remaining_positions = sequence_length - sequence_position
            if missing_axes and remaining_positions == len(missing_axes):
                candidates = [axis for axis in available_axes if axis in missing_axes]
            else:
                candidates = available_axes
            axis = rng.choice(candidates)
            prior_ids.append(pools[axis].pop(rng.randrange(len(pools[axis]))))
            axes.append(axis)

    return tuple(
        {
            "sequence_position": sequence_position,
            "prior_id": prior_id,
            "axis": axis,
        }
        for sequence_position, (prior_id, axis) in enumerate(zip(prior_ids, axes))
    )


def handoff_gate(
    segment_successes: Iterable[bool],
    handoff_state_preserved: Iterable[bool],
) -> bool:
    """Pass only a sequence whose segments and no-reset handoffs all succeeded."""

    segment_successes = tuple(segment_successes)
    handoff_state_preserved = tuple(handoff_state_preserved)
    validate_sequence_length(len(segment_successes))
    expected_handoffs = len(segment_successes) - 1
    if len(handoff_state_preserved) != expected_handoffs:
        raise ValueError(
            f"expected {expected_handoffs} handoff results, got {len(handoff_state_preserved)}"
        )
    for name, values in (
        ("segment_successes", segment_successes),
        ("handoff_state_preserved", handoff_state_preserved),
    ):
        if any(not isinstance(value, bool) for value in values):
            raise ValueError(f"{name} must contain only booleans")
    return all(segment_successes) and all(handoff_state_preserved)


def _hard_case_key(sequence_position: int, axis: str) -> HardCaseKey:
    sequence_position = _require_int("sequence_position", sequence_position)
    if not 0 <= sequence_position < MAX_SEQUENCE_LENGTH:
        raise ValueError(
            f"sequence_position must be in [0, {MAX_SEQUENCE_LENGTH}), got {sequence_position}"
        )
    if axis not in (HORIZONTAL_AXIS, VERTICAL_AXIS):
        raise ValueError(f"unsupported wall-brush axis: {axis!r}")
    return sequence_position, axis


def hard_case_difficulty_score(
    sequence_position: int,
    axis: str,
    success_history: SuccessHistory,
) -> float:
    """Return the Laplace-smoothed failure rate for a position-and-axis case."""

    key = _hard_case_key(sequence_position, axis)
    outcomes = tuple(success_history.get(key, ()))
    if any(not isinstance(outcome, bool) for outcome in outcomes):
        raise ValueError(f"success history for {key!r} must contain only booleans")
    failure_count = sum(not outcome for outcome in outcomes)
    return (failure_count + 1.0) / (len(outcomes) + 2.0)


def weighted_sample_hard_case(
    difficulty_weights: DifficultyWeights,
    seed: int,
) -> HardCaseKey:
    """Select one ``(sequence_position, axis)`` key by deterministic weighted draw."""

    seed = _require_int("seed", seed)
    weighted_keys = []
    for raw_key, raw_weight in difficulty_weights.items():
        if not isinstance(raw_key, tuple) or len(raw_key) != 2:
            raise ValueError(
                "hard-case weights must use (sequence_position, axis) tuple keys"
            )
        key = _hard_case_key(raw_key[0], raw_key[1])
        if isinstance(raw_weight, bool):
            raise ValueError(f"difficulty weight for {key!r} must be a finite non-negative number")
        try:
            weight = float(raw_weight)
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError(
                f"difficulty weight for {key!r} must be a finite non-negative number"
            ) from error
        if not math.isfinite(weight) or weight < 0.0:
            raise ValueError(f"difficulty weight for {key!r} must be a finite non-negative number")
        weighted_keys.append((key, weight))

    weighted_keys.sort(key=lambda item: item[0])
    total_weight = sum(weight for _, weight in weighted_keys)
    if total_weight <= 0.0:
        raise ValueError("hard-case weights must contain at least one positive value")

    threshold = random.Random(seed).random() * total_weight
    cumulative_weight = 0.0
    for key, weight in weighted_keys:
        cumulative_weight += weight
        if threshold < cumulative_weight:
            return key
    return next(key for key, weight in reversed(weighted_keys) if weight > 0.0)
