#!/usr/bin/env python3
"""Distill horizontal and vertical wall-brush experts into one commanded actor."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import random
from pathlib import Path

import torch
from torch import nn

from wall_brush_distillation_contract import (
    ACTION_DIM,
    NORMALIZATION_EPS,
    OBSERVATION_ABLATIONS,
    STUDENT_OBSERVATION_DIM,
    TEACHER_OBSERVATION_DIM,
    observation_ablation_ranges,
    validate_teacher_dataset_metadata,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--horizontal_dataset", required=True)
    parser.add_argument("--vertical_dataset", required=True)
    parser.add_argument("--template_checkpoint", required=True)
    parser.add_argument("--output_checkpoint", required=True)
    parser.add_argument("--report", default="")
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=8192)
    parser.add_argument("--learning_rate", type=float, default=3.0e-4)
    parser.add_argument("--weight_decay", type=float, default=1.0e-6)
    parser.add_argument("--validation_fraction", type=float, default=0.15)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--split_seed",
        type=int,
        default=42,
        help="Fixed trajectory split seed; keep this constant when measuring training-seed variance.",
    )
    parser.add_argument(
        "--observation_ablation",
        choices=OBSERVATION_ABLATIONS,
        default="none",
        help="Zero and structurally disconnect selected observation features.",
    )
    return parser.parse_args()


def _torch_load(path: str | Path, device: str | torch.device = "cpu"):
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=device)


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_teacher_dataset(path: str | Path, axis: str) -> dict:
    payload = _torch_load(path)
    if not isinstance(payload, dict):
        raise ValueError(f"teacher dataset must be a dictionary: {path}")
    metadata = payload.get("metadata", {})
    validate_teacher_dataset_metadata(metadata, expected_axis=axis)

    observations = payload.get("observations")
    actions = payload.get("actions")
    prior_ids = payload.get("prior_ids")
    if not all(torch.is_tensor(value) for value in (observations, actions, prior_ids)):
        raise ValueError(f"teacher dataset tensors are missing: {path}")
    if observations.ndim != 2 or observations.shape[1] != STUDENT_OBSERVATION_DIM:
        raise ValueError(f"observations must be [N, {STUDENT_OBSERVATION_DIM}], got {tuple(observations.shape)}")
    if actions.ndim != 2 or actions.shape != (observations.shape[0], ACTION_DIM):
        raise ValueError(f"actions must be [N, {ACTION_DIM}], got {tuple(actions.shape)}")
    if prior_ids.ndim != 1 or prior_ids.shape[0] != observations.shape[0]:
        raise ValueError("prior_ids must contain one id per observation")
    if observations.shape[0] != int(metadata["sample_count"]):
        raise ValueError("metadata sample_count does not match the dataset")
    if not torch.isfinite(observations).all() or not torch.isfinite(actions).all():
        raise ValueError("teacher dataset contains non-finite values")
    return {
        "observations": observations.float().contiguous(),
        "actions": actions.float().contiguous(),
        "prior_ids": prior_ids.long().contiguous(),
        "metadata": metadata,
    }


def split_by_prior_id(prior_ids: torch.Tensor, validation_fraction: float, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Split complete trajectories so validation never sees training prior ids."""

    if not 0.0 < validation_fraction < 0.5:
        raise ValueError("validation_fraction must be in (0, 0.5)")
    unique_ids = torch.unique(prior_ids.cpu(), sorted=True)
    if unique_ids.numel() < 2:
        raise ValueError("at least two prior ids are required for a trajectory-level split")
    generator = torch.Generator().manual_seed(seed)
    shuffled = unique_ids[torch.randperm(unique_ids.numel(), generator=generator)]
    validation_count = max(1, min(unique_ids.numel() - 1, int(round(unique_ids.numel() * validation_fraction))))
    validation_ids = shuffled[:validation_count]
    validation_mask = torch.isin(prior_ids.cpu(), validation_ids)
    return ~validation_mask, validation_mask


class ActorMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(STUDENT_OBSERVATION_DIM, 512),
            nn.ELU(),
            nn.Linear(512, 256),
            nn.ELU(),
            nn.Linear(256, 256),
            nn.ELU(),
            nn.Linear(256, ACTION_DIM),
        )

    def forward(self, normalized_observation: torch.Tensor) -> torch.Tensor:
        return self.mlp(normalized_observation)


def apply_observation_ablation(
    observations: torch.Tensor,
    masked_ranges: tuple[tuple[int, int], ...],
) -> torch.Tensor:
    """Zero ablated raw features before normalization."""

    if not masked_ranges:
        return observations
    masked = observations.clone()
    for start, end in masked_ranges:
        masked[:, start:end] = 0.0
    return masked


def zero_masked_first_layer(model: ActorMLP, masked_ranges: tuple[tuple[int, int], ...]) -> None:
    """Make the saved actor invariant to ablated features at inference time."""

    with torch.no_grad():
        for start, end in masked_ranges:
            model.mlp[0].weight[:, start:end] = 0.0


def adapt_normalized_first_layer(
    old_weight: torch.Tensor,
    old_bias: torch.Tensor,
    old_mean: torch.Tensor,
    old_std: torch.Tensor,
    new_mean: torch.Tensor,
    new_std: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Change normalizers while preserving the template actor's 992D function."""

    old_mean = old_mean.reshape(-1)
    old_std = old_std.reshape(-1).clamp_min(1.0e-6)
    new_mean = new_mean.reshape(-1)
    new_std = new_std.reshape(-1).clamp_min(1.0e-6)
    if old_weight.shape[1] != TEACHER_OBSERVATION_DIM:
        raise ValueError(f"template first layer must be {TEACHER_OBSERVATION_DIM}D")
    if new_mean.numel() != STUDENT_OBSERVATION_DIM or new_std.numel() != STUDENT_OBSERVATION_DIM:
        raise ValueError(f"student normalizer must be {STUDENT_OBSERVATION_DIM}D")

    adjusted_weight = old_weight.new_zeros((old_weight.shape[0], STUDENT_OBSERVATION_DIM))
    old_scale = old_std + NORMALIZATION_EPS
    new_scale = new_std + NORMALIZATION_EPS
    scale = new_scale[:TEACHER_OBSERVATION_DIM] / old_scale
    adjusted_weight[:, :TEACHER_OBSERVATION_DIM] = old_weight * scale.unsqueeze(0)
    offset = (new_mean[:TEACHER_OBSERVATION_DIM] - old_mean) / old_scale
    adjusted_bias = old_bias + old_weight @ offset
    return adjusted_weight, adjusted_bias


def _normalizer_values(state: dict) -> tuple[torch.Tensor, torch.Tensor]:
    try:
        return state["obs_normalizer._mean"].reshape(-1), state["obs_normalizer._std"].reshape(-1)
    except KeyError as exc:
        raise ValueError(f"template checkpoint is missing actor normalizer key: {exc}") from exc


def _initialize_actor_from_template(
    model: ActorMLP,
    actor_state: dict,
    new_mean: torch.Tensor,
    new_std: torch.Tensor,
) -> None:
    old_mean, old_std = _normalizer_values(actor_state)
    required = ["mlp.0.weight", "mlp.0.bias", "mlp.2.weight", "mlp.2.bias", "mlp.4.weight", "mlp.4.bias", "mlp.6.weight", "mlp.6.bias"]
    missing = [key for key in required if key not in actor_state]
    if missing:
        raise ValueError(f"template actor is missing keys: {missing}")
    first_weight, first_bias = adapt_normalized_first_layer(
        actor_state["mlp.0.weight"],
        actor_state["mlp.0.bias"],
        old_mean,
        old_std,
        new_mean,
        new_std,
    )
    state = {key: actor_state[key].detach().clone() for key in required}
    state["mlp.0.weight"] = first_weight
    state["mlp.0.bias"] = first_bias
    model.load_state_dict(state, strict=True)


def _expand_normalizer_state(state: dict, mean: torch.Tensor, variance: torch.Tensor, std: torch.Tensor) -> None:
    for key, value in (
        ("obs_normalizer._mean", mean),
        ("obs_normalizer._var", variance),
        ("obs_normalizer._std", std),
    ):
        if key not in state:
            raise ValueError(f"checkpoint state is missing {key}")
        state[key] = value.reshape(1, -1).to(dtype=state[key].dtype, device=state[key].device)


def set_normalizer_count(state: dict, sample_count: int) -> None:
    key = "obs_normalizer.count"
    if key not in state:
        raise ValueError(f"checkpoint state is missing {key}")
    state[key] = torch.as_tensor(sample_count, dtype=state[key].dtype, device=state[key].device)


def _expand_critic_state(critic_state: dict) -> dict:
    expanded = copy.deepcopy(critic_state)
    for key, fill in (
        ("obs_normalizer._mean", 0.0),
        ("obs_normalizer._var", 1.0),
        ("obs_normalizer._std", 1.0),
    ):
        if key not in expanded:
            raise ValueError(f"template critic is missing {key}")
        value = expanded[key]
        if value.shape[-1] != TEACHER_OBSERVATION_DIM:
            raise ValueError(f"template critic {key} must be {TEACHER_OBSERVATION_DIM}D")
        suffix = torch.full((*value.shape[:-1], 2), fill, dtype=value.dtype, device=value.device)
        expanded[key] = torch.cat([value, suffix], dim=-1)
    first_weight = expanded.get("mlp.0.weight")
    if first_weight is None or first_weight.shape[1] != TEACHER_OBSERVATION_DIM:
        raise ValueError("template critic first layer is incompatible")
    expanded["mlp.0.weight"] = torch.cat(
        [first_weight, first_weight.new_zeros((first_weight.shape[0], 2))], dim=1
    )
    return expanded


def _axis_mse(model: nn.Module, x: torch.Tensor, y: torch.Tensor, axis: torch.Tensor) -> tuple[float, dict[str, float]]:
    model.eval()
    with torch.inference_mode():
        per_sample = (model(x) - y).square().mean(dim=1)
    values = {}
    for axis_id, name in ((0, "horizontal"), (1, "vertical")):
        mask = axis == axis_id
        values[name] = float(per_sample[mask].mean().item())
    return float(per_sample.mean().item()), values


def main() -> None:
    args = parse_args()
    if args.epochs <= 0 or args.batch_size <= 0 or args.patience <= 0:
        raise ValueError("epochs, batch_size, and patience must be positive")
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    horizontal = _load_teacher_dataset(args.horizontal_dataset, "horizontal")
    vertical = _load_teacher_dataset(args.vertical_dataset, "vertical")
    h_train, h_validation = split_by_prior_id(horizontal["prior_ids"], args.validation_fraction, args.split_seed)
    v_train, v_validation = split_by_prior_id(
        vertical["prior_ids"], args.validation_fraction, args.split_seed + 1
    )

    def combine(mask_h: torch.Tensor, mask_v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        observations = torch.cat([horizontal["observations"][mask_h], vertical["observations"][mask_v]])
        actions = torch.cat([horizontal["actions"][mask_h], vertical["actions"][mask_v]])
        axes = torch.cat(
            [torch.zeros(int(mask_h.sum()), dtype=torch.long), torch.ones(int(mask_v.sum()), dtype=torch.long)]
        )
        return observations, actions, axes

    train_observations, train_actions, train_axes = combine(h_train, v_train)
    validation_observations, validation_actions, validation_axes = combine(h_validation, v_validation)
    masked_ranges = observation_ablation_ranges(args.observation_ablation)
    train_observations = apply_observation_ablation(train_observations, masked_ranges)
    validation_observations = apply_observation_ablation(validation_observations, masked_ranges)
    mean = train_observations.mean(dim=0)
    variance = train_observations.var(dim=0, unbiased=False).clamp_min(1.0e-8)
    std = variance.sqrt().clamp_min(1.0e-4)

    device = torch.device(args.device)
    train_x = ((train_observations - mean) / (std + NORMALIZATION_EPS)).to(device)
    train_y = train_actions.to(device)
    train_axis = train_axes.to(device)
    validation_x = ((validation_observations - mean) / (std + NORMALIZATION_EPS)).to(device)
    validation_y = validation_actions.to(device)
    validation_axis = validation_axes.to(device)

    template = _torch_load(args.template_checkpoint)
    if not isinstance(template, dict) or "actor_state_dict" not in template or "critic_state_dict" not in template:
        raise ValueError("template checkpoint must contain actor_state_dict and critic_state_dict")
    model = ActorMLP().to(device)
    _initialize_actor_from_template(model, template["actor_state_dict"], mean, std)
    zero_masked_first_layer(model, masked_ranges)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)

    axis_counts = torch.bincount(train_axis, minlength=2).float()
    sample_weights = train_axis.new_empty(train_axis.shape, dtype=torch.float32)
    sample_weights[train_axis == 0] = train_axis.numel() / (2.0 * axis_counts[0])
    sample_weights[train_axis == 1] = train_axis.numel() / (2.0 * axis_counts[1])

    best_state = None
    best_validation = math.inf
    best_axis_validation = {}
    best_epoch = -1
    stale_epochs = 0
    generator = torch.Generator(device=device).manual_seed(args.seed)
    history = []
    for epoch in range(args.epochs):
        model.train()
        permutation = torch.randperm(train_x.shape[0], generator=generator, device=device)
        weighted_loss_sum = 0.0
        sample_count = 0
        for start in range(0, permutation.numel(), args.batch_size):
            indices = permutation[start : start + args.batch_size]
            optimizer.zero_grad(set_to_none=True)
            per_sample_loss = (model(train_x[indices]) - train_y[indices]).square().mean(dim=1)
            loss = (per_sample_loss * sample_weights[indices]).mean()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            zero_masked_first_layer(model, masked_ranges)
            weighted_loss_sum += float(loss.item()) * indices.numel()
            sample_count += indices.numel()

        validation_mse, axis_validation_mse = _axis_mse(model, validation_x, validation_y, validation_axis)
        epoch_metrics = {
            "epoch": epoch + 1,
            "training_mse": weighted_loss_sum / max(1, sample_count),
            "validation_mse": validation_mse,
            "axis_validation_mse": axis_validation_mse,
        }
        history.append(epoch_metrics)
        print(json.dumps(epoch_metrics, sort_keys=True))
        if validation_mse < best_validation - 1.0e-9:
            best_validation = validation_mse
            best_axis_validation = axis_validation_mse
            best_epoch = epoch + 1
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= args.patience:
                break

    if best_state is None:
        raise RuntimeError("distillation did not produce a checkpoint")
    model.load_state_dict(best_state)

    actor_state = copy.deepcopy(template["actor_state_dict"])
    _expand_normalizer_state(actor_state, mean, variance, std)
    set_normalizer_count(actor_state, int(train_x.shape[0]))
    for key, value in best_state.items():
        actor_state[key] = value.to(dtype=actor_state[key].dtype)
    critic_state = _expand_critic_state(template["critic_state_dict"])
    set_normalizer_count(critic_state, int(train_x.shape[0]))
    report = {
        "horizontal_dataset": str(Path(args.horizontal_dataset).resolve()),
        "horizontal_dataset_sha256": sha256_file(args.horizontal_dataset),
        "vertical_dataset": str(Path(args.vertical_dataset).resolve()),
        "vertical_dataset_sha256": sha256_file(args.vertical_dataset),
        "template_checkpoint": str(Path(args.template_checkpoint).resolve()),
        "template_checkpoint_sha256": sha256_file(args.template_checkpoint),
        "output_checkpoint": str(Path(args.output_checkpoint).resolve()),
        "observation_dim": STUDENT_OBSERVATION_DIM,
        "action_dim": ACTION_DIM,
        "normalization_eps": NORMALIZATION_EPS,
        "seed": args.seed,
        "train_seed": args.seed,
        "split_seed": args.split_seed,
        "observation_ablation": args.observation_ablation,
        "masked_observation_ranges": [list(item) for item in masked_ranges],
        "training_sample_count": int(train_x.shape[0]),
        "validation_sample_count": int(validation_x.shape[0]),
        "best_epoch": best_epoch,
        "validation_mse": best_validation,
        "axis_validation_mse": best_axis_validation,
        "history": history,
    }
    output = {
        "actor_state_dict": actor_state,
        "critic_state_dict": critic_state,
        "optimizer_state_dict": None,
        "iter": 0,
        "infos": {"distillation": report},
    }
    output_path = Path(args.output_checkpoint)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(output, output_path)
    report_path = Path(args.report) if args.report else output_path.with_suffix(".json")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"[INFO] Saved distilled checkpoint: {output_path}")
    print(f"[INFO] Saved distillation report: {report_path}")


if __name__ == "__main__":
    main()
