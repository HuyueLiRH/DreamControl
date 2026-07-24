#!/usr/bin/env python3
"""Compute TMR reference-distribution FID for DreamControl G1 rollouts."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import types
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from kimodo.metrics.tmr import calculate_activation_statistics, calculate_frechet_distance
from kimodo.model import load_model


SOMA30_NAMES = (
    "Hips",
    "Spine1",
    "Spine2",
    "Chest",
    "Neck1",
    "Neck2",
    "Head",
    "Jaw",
    "LeftEye",
    "RightEye",
    "LeftShoulder",
    "LeftArm",
    "LeftForeArm",
    "LeftHand",
    "LeftHandThumbEnd",
    "LeftHandMiddleEnd",
    "RightShoulder",
    "RightArm",
    "RightForeArm",
    "RightHand",
    "RightHandThumbEnd",
    "RightHandMiddleEnd",
    "LeftLeg",
    "LeftShin",
    "LeftFoot",
    "LeftToeBase",
    "RightLeg",
    "RightShin",
    "RightFoot",
    "RightToeBase",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("rollout", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--embeddings-output", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--source-fps", type=float, default=25.0)
    parser.add_argument("--tmr-fps", type=float, default=30.0)
    parser.add_argument("--window-frames", type=int, default=196)
    parser.add_argument("--windows-per-motion", type=int, default=5)
    parser.add_argument("--overall-sample-count", type=int, default=1000)
    parser.add_argument("--direction-sample-count", type=int, default=500)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--seed", type=int, default=20260713)
    parser.add_argument("--horizontal-count", type=int, default=102)
    parser.add_argument("--include-failed", action="store_true")
    parser.add_argument("--limit-motions", type=int)
    return parser.parse_args()


def unit(vector: torch.Tensor, fallback: torch.Tensor | None = None) -> torch.Tensor:
    norm = torch.linalg.vector_norm(vector, dim=-1, keepdim=True)
    result = vector / norm.clamp_min(1.0e-8)
    if fallback is not None:
        result = torch.where(norm > 1.0e-8, result, fallback)
    return result


def map_g1_landmarks_to_soma30(
    points_dc: torch.Tensor, keypoint_names: list[str]
) -> torch.Tensor:
    """Map corrected-USD G1 landmarks to SOMA30 global positions.

    DreamControl uses z-up coordinates. KIMODO/TMR uses y-up coordinates, so
    (x, y, z)_DC becomes (y, z, x)_KIMODO. Synthetic face, finger, and toe
    endpoints are deterministic functions of measured G1 landmarks.
    """

    index = {name: idx for idx, name in enumerate(keypoint_names)}
    required = {
        "pelvis",
        "waist_yaw_link",
        "waist_roll_link",
        "torso_link",
        "head_link",
        "left_shoulder_pitch_link",
        "left_shoulder_yaw_link",
        "left_elbow_link",
        "left_wrist_yaw_link",
        "left_rubber_hand",
        "right_shoulder_pitch_link",
        "right_shoulder_yaw_link",
        "right_elbow_link",
        "right_wrist_yaw_link",
        "right_rubber_hand",
        "left_hip_pitch_link",
        "left_knee_link",
        "left_ankle_roll_link",
        "right_hip_pitch_link",
        "right_knee_link",
        "right_ankle_roll_link",
    }
    missing = sorted(required.difference(index))
    if missing:
        raise ValueError(f"Missing G1 FK landmarks: {missing}")

    points = points_dc[..., [1, 2, 0]]

    def p(name: str) -> torch.Tensor:
        return points[..., index[name], :]

    pelvis = p("pelvis")
    chest = p("torso_link")
    head = p("head_link")
    left_shoulder = p("left_shoulder_pitch_link")
    right_shoulder = p("right_shoulder_pitch_link")

    lateral = unit(left_shoulder - right_shoulder)
    up = unit(head - pelvis)
    forward = unit(torch.cross(lateral, up, dim=-1))
    up = unit(torch.cross(forward, lateral, dim=-1))

    left_wrist = p("left_wrist_yaw_link")
    right_wrist = p("right_wrist_yaw_link")
    left_rubber = p("left_rubber_hand")
    right_rubber = p("right_rubber_hand")
    left_hand_dir = unit(left_rubber - left_wrist, fallback=forward)
    right_hand_dir = unit(right_rubber - right_wrist, fallback=forward)

    values = {
        "Hips": pelvis,
        "Spine1": p("waist_yaw_link"),
        "Spine2": p("waist_roll_link"),
        "Chest": chest,
        "Neck1": chest + 0.45 * (head - chest),
        "Neck2": chest + 0.72 * (head - chest),
        "Head": head,
        "Jaw": head + 0.055 * forward - 0.055 * up,
        "LeftEye": head + 0.032 * lateral + 0.050 * forward + 0.025 * up,
        "RightEye": head - 0.032 * lateral + 0.050 * forward + 0.025 * up,
        "LeftShoulder": left_shoulder,
        "LeftArm": p("left_shoulder_yaw_link"),
        "LeftForeArm": p("left_elbow_link"),
        "LeftHand": left_wrist,
        "LeftHandThumbEnd": left_wrist + 0.78 * (left_rubber - left_wrist) - 0.020 * lateral,
        "LeftHandMiddleEnd": left_rubber + 0.020 * left_hand_dir,
        "RightShoulder": right_shoulder,
        "RightArm": p("right_shoulder_yaw_link"),
        "RightForeArm": p("right_elbow_link"),
        "RightHand": right_wrist,
        "RightHandThumbEnd": right_wrist + 0.78 * (right_rubber - right_wrist) + 0.020 * lateral,
        "RightHandMiddleEnd": right_rubber + 0.020 * right_hand_dir,
        "LeftLeg": p("left_hip_pitch_link"),
        "LeftShin": p("left_knee_link"),
        "LeftFoot": p("left_ankle_roll_link"),
        "LeftToeBase": p("left_ankle_roll_link") + 0.130 * forward,
        "RightLeg": p("right_hip_pitch_link"),
        "RightShin": p("right_knee_link"),
        "RightFoot": p("right_ankle_roll_link"),
        "RightToeBase": p("right_ankle_roll_link") + 0.130 * forward,
    }
    mapped = torch.stack([values[name] for name in SOMA30_NAMES], dim=-2)
    if not torch.isfinite(mapped).all():
        raise ValueError("Non-finite SOMA30 positions after G1 landmark mapping")
    return mapped


def resample(motions: torch.Tensor, source_fps: float, target_fps: float) -> torch.Tensor:
    source_frames = motions.shape[1]
    duration = (source_frames - 1) / source_fps
    target_frames = int(round(duration * target_fps)) + 1
    flattened = motions.permute(0, 2, 3, 1).reshape(motions.shape[0], -1, source_frames)
    resized = F.interpolate(flattened, size=target_frames, mode="linear", align_corners=True)
    return resized.reshape(motions.shape[0], motions.shape[2], 3, target_frames).permute(0, 3, 1, 2)


def make_windows(
    motions: torch.Tensor,
    prior_ids: np.ndarray,
    window_frames: int,
    windows_per_motion: int,
    horizontal_count: int,
) -> tuple[torch.Tensor, np.ndarray, np.ndarray, np.ndarray]:
    if motions.shape[1] < window_frames:
        raise ValueError(f"Motion has {motions.shape[1]} frames, shorter than window {window_frames}")
    starts = np.rint(np.linspace(0, motions.shape[1] - window_frames, windows_per_motion)).astype(np.int64)
    clips = torch.stack([motions[:, start : start + window_frames] for start in starts], dim=1)
    clips = clips.reshape(-1, window_frames, motions.shape[2], 3)
    clip_prior_ids = np.repeat(prior_ids, windows_per_motion)
    clip_starts = np.tile(starts, len(prior_ids))
    directions = np.where(clip_prior_ids < horizontal_count, "horizontal", "vertical")
    return clips, clip_prior_ids, clip_starts, directions


def encode_motion(model, clips: torch.Tensor, batch_size: int, device: str) -> np.ndarray:
    embeddings = []
    skeleton = model.motion_rep.skeleton
    with torch.inference_mode():
        for start in range(0, len(clips), batch_size):
            batch = clips[start : start + batch_size].to(device=device, dtype=torch.float32)
            lengths = torch.full((len(batch),), batch.shape[1], device=device, dtype=torch.long)
            encoded = model.encode_motion(
                batch,
                original_skeleton=skeleton,
                lengths=lengths,
                unit_vector=True,
            )
            embeddings.append(encoded.detach().cpu().numpy())
    result = np.concatenate(embeddings, axis=0).astype(np.float64)
    if result.ndim != 2 or not np.isfinite(result).all():
        raise ValueError(f"Invalid TMR embeddings: shape={result.shape}")
    return result


def install_tmr_batch_translation_fix(model) -> None:
    """Fix KIMODO's [B,T] + [B] translation broadcast for batched TMR encoding."""

    def translate_2d(motion_rep, features: torch.Tensor, translation_2d: torch.Tensor) -> torch.Tensor:
        if translation_2d.ndim == 1:
            translation_2d = translation_2d.unsqueeze(0).repeat(features.shape[0], 1)
        result = features.clone()
        root = result[:, :, motion_rep.slice_dict["root_pos"]]
        root[:, :, 0] += translation_2d[:, 0].unsqueeze(1)
        root[:, :, 2] += translation_2d[:, 1].unsqueeze(1)
        return result

    model.motion_rep.translate_2d = types.MethodType(translate_2d, model.motion_rep)


def fid(first: np.ndarray, second: np.ndarray) -> float:
    mu1, cov1 = calculate_activation_statistics(first)
    mu2, cov2 = calculate_activation_statistics(second)
    return float(calculate_frechet_distance(mu1, cov1, mu2, cov2))


def summarize_fids(values: list[float]) -> dict[str, float | int]:
    array = np.asarray(values, dtype=np.float64)
    std = float(array.std(ddof=1)) if len(array) > 1 else 0.0
    return {
        "repeats": int(len(array)),
        "mean": float(array.mean()),
        "std": std,
        "ci95_half_width": float(1.96 * std / np.sqrt(max(1, len(array)))),
        "min": float(array.min()),
        "max": float(array.max()),
    }


def group_metrics(
    policy: np.ndarray,
    reference: np.ndarray,
    indices: np.ndarray,
    clip_prior_ids: np.ndarray,
    sample_count: int,
    repeats: int,
    seed: int,
) -> dict:
    if len(indices) < 2:
        raise ValueError("FID requires at least two clips")
    count = min(sample_count, len(indices))
    rng = np.random.default_rng(seed)
    repeated_fids = []
    reference_split_fids = []
    cluster_bootstrap_fids = []
    unique_prior_ids = np.unique(clip_prior_ids[indices])
    for _ in range(repeats):
        selected = rng.choice(indices, size=count, replace=False)
        repeated_fids.append(fid(policy[selected], reference[selected]))

        sampled_prior_ids = rng.choice(unique_prior_ids, size=len(unique_prior_ids), replace=True)
        sampled_clip_indices = np.concatenate(
            [indices[clip_prior_ids[indices] == prior_id] for prior_id in sampled_prior_ids]
        )
        cluster_bootstrap_fids.append(fid(policy[sampled_clip_indices], reference[sampled_clip_indices]))

        shuffled_prior_ids = rng.permutation(unique_prior_ids)
        split_at = len(shuffled_prior_ids) // 2
        first_prior_ids = shuffled_prior_ids[:split_at]
        second_prior_ids = shuffled_prior_ids[split_at:]
        first = indices[np.isin(clip_prior_ids[indices], first_prior_ids)]
        second = indices[np.isin(clip_prior_ids[indices], second_prior_ids)]
        reference_split_fids.append(fid(reference[first], reference[second]))
    similarities = (np.sum(policy[indices] * reference[indices], axis=1) + 1.0) / 2.0
    return {
        "unique_clip_count": int(len(indices)),
        "full_fid": fid(policy[indices], reference[indices]),
        "repeated_subsample_count": int(count),
        "repeated_subsample_fid": summarize_fids(repeated_fids),
        "unique_motion_count": int(len(unique_prior_ids)),
        "trajectory_cluster_bootstrap_fid": summarize_fids(cluster_bootstrap_fids),
        "reference_disjoint_motion_split_fid_floor": summarize_fids(reference_split_fids),
        "paired_tmr_similarity_mean": float(similarities.mean()),
        "paired_tmr_similarity_std": float(similarities.std(ddof=1)),
    }


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    args = parse_args()
    data = np.load(args.rollout, allow_pickle=False)
    policy = torch.from_numpy(data["policy_global_keypoints"].astype(np.float32))
    reference = torch.from_numpy(data["reference_global_keypoints"].astype(np.float32))
    prior_ids = data["prior_ids"].astype(np.int64)
    successful = data["task_success"].astype(bool)
    survived = data["survived"].astype(bool)
    keypoint_names = data["keypoint_names"].tolist()

    if policy.shape != reference.shape or policy.shape[0] != len(prior_ids):
        raise ValueError("Rollout policy/reference metadata shapes do not agree")
    keep = np.ones(len(prior_ids), dtype=bool) if args.include_failed else successful
    kept_indices = np.flatnonzero(keep)
    if args.limit_motions is not None:
        horizontal = kept_indices[prior_ids[kept_indices] < args.horizontal_count]
        vertical = kept_indices[prior_ids[kept_indices] >= args.horizontal_count]
        horizontal_limit = (args.limit_motions + 1) // 2
        vertical_limit = args.limit_motions // 2
        kept_indices = np.concatenate([horizontal[:horizontal_limit], vertical[:vertical_limit]])
    policy = policy[kept_indices]
    reference = reference[kept_indices]
    kept_prior_ids = prior_ids[kept_indices]

    policy_soma = resample(
        map_g1_landmarks_to_soma30(policy, keypoint_names), args.source_fps, args.tmr_fps
    )
    reference_soma = resample(
        map_g1_landmarks_to_soma30(reference, keypoint_names), args.source_fps, args.tmr_fps
    )
    policy_clips, clip_prior_ids, clip_starts, directions = make_windows(
        policy_soma,
        kept_prior_ids,
        args.window_frames,
        args.windows_per_motion,
        args.horizontal_count,
    )
    reference_clips, _, _, _ = make_windows(
        reference_soma,
        kept_prior_ids,
        args.window_frames,
        args.windows_per_motion,
        args.horizontal_count,
    )

    os.environ.setdefault("LOCAL_CACHE", "True")
    model = load_model(
        "tmr-soma-rp",
        device=args.device,
        default_family="TMR",
        text_encoder=torch.nn.Identity(),
    )
    install_tmr_batch_translation_fix(model)
    policy_embeddings = encode_motion(model, policy_clips, args.batch_size, args.device)
    reference_embeddings = encode_motion(model, reference_clips, args.batch_size, args.device)

    all_indices = np.arange(len(policy_embeddings))
    horizontal_indices = np.flatnonzero(directions == "horizontal")
    vertical_indices = np.flatnonzero(directions == "vertical")
    report = {
        "metric": "TMR/FID/policy_prior",
        "interpretation": "Frechet distance between policy-rollout and matched-prior TMR motion embeddings; lower is better.",
        "comparability_warning": (
            "The released encoder is SOMA30, not G1. A fixed anatomical G1-to-SOMA30 landmark mapping is applied "
            "to both distributions. These values are for within-study comparison and are not directly comparable "
            "to HumanML3D or native-SOMA generation FID values."
        ),
        "rollout": str(args.rollout.resolve()),
        "rollout_sha256": sha256(args.rollout),
        "checkpoint": str(data["checkpoint"].item()),
        "task": str(data["task"].item()),
        "encoder": "nvidia/TMR-SOMA-RP-v1",
        "encoder_embedding_dim": int(policy_embeddings.shape[1]),
        "source_motion_count": int(len(prior_ids)),
        "source_success_count": int(successful.sum()),
        "source_survival_count": int(survived.sum()),
        "failed_prior_ids": prior_ids[~successful].tolist(),
        "included_motion_count": int(len(kept_prior_ids)),
        "include_failed": bool(args.include_failed),
        "source_fps": float(args.source_fps),
        "tmr_fps": float(args.tmr_fps),
        "source_frames": int(policy.shape[1]),
        "resampled_frames": int(policy_soma.shape[1]),
        "window_frames": int(args.window_frames),
        "window_duration_s": float(args.window_frames / args.tmr_fps),
        "windows_per_motion": int(args.windows_per_motion),
        "window_starts": sorted(np.unique(clip_starts).tolist()),
        "clip_count": int(len(policy_clips)),
        "clip_dependence_warning": (
            "Overlapping windows from the same physical rollout are correlated and are not independent motions."
        ),
        "g1_keypoint_names": keypoint_names,
        "soma30_names": list(SOMA30_NAMES),
        "groups": {
            "overall": group_metrics(
                policy_embeddings,
                reference_embeddings,
                all_indices,
                clip_prior_ids,
                args.overall_sample_count,
                args.repeats,
                args.seed,
            ),
            "horizontal": group_metrics(
                policy_embeddings,
                reference_embeddings,
                horizontal_indices,
                clip_prior_ids,
                args.direction_sample_count,
                args.repeats,
                args.seed + 1,
            ),
            "vertical": group_metrics(
                policy_embeddings,
                reference_embeddings,
                vertical_indices,
                clip_prior_ids,
                args.direction_sample_count,
                args.repeats,
                args.seed + 2,
            ),
        },
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if args.embeddings_output:
        args.embeddings_output.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            args.embeddings_output,
            policy_embeddings=policy_embeddings.astype(np.float32),
            reference_embeddings=reference_embeddings.astype(np.float32),
            prior_ids=clip_prior_ids,
            window_starts=clip_starts,
            directions=directions,
        )
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
