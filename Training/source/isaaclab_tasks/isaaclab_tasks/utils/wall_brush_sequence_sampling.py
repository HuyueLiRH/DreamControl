"""GPU-friendly sampling helpers for wall-brush stroke sequences."""

from __future__ import annotations


def validate_family_sampling_counts(
    *,
    batch_size: int,
    total_motion_count: int,
    horizontal_motion_count: int,
    sample_width: int,
) -> tuple[int, int]:
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if sample_width <= 0:
        raise ValueError("sample_width must be positive")
    if not 0 < horizontal_motion_count < total_motion_count:
        raise ValueError("motion counts must define non-empty horizontal and vertical families")
    horizontal_size = horizontal_motion_count
    vertical_size = total_motion_count - horizontal_motion_count
    if min(horizontal_size, vertical_size) < sample_width:
        raise ValueError("each motion family must contain at least sample_width unique priors")
    return horizontal_size, vertical_size


def sample_unique_family_motion_ids(
    *,
    batch_size: int,
    total_motion_count: int,
    horizontal_motion_count: int,
    sample_width: int,
    device,
):
    """Return per-environment H/V prior IDs sampled without replacement."""

    import torch

    horizontal_size, vertical_size = validate_family_sampling_counts(
        batch_size=batch_size,
        total_motion_count=total_motion_count,
        horizontal_motion_count=horizontal_motion_count,
        sample_width=sample_width,
    )
    horizontal_scores = torch.rand((batch_size, horizontal_size), device=device)
    vertical_scores = torch.rand((batch_size, vertical_size), device=device)
    horizontal = horizontal_scores.topk(sample_width, dim=1).indices
    vertical = vertical_scores.topk(sample_width, dim=1).indices + horizontal_motion_count
    return horizontal, vertical
