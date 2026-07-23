#!/usr/bin/env python3
"""Integrity helpers for resumable wall-brush publication experiments."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def payload_fingerprint(payload: dict) -> str:
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(canonical).hexdigest()


def write_or_validate_manifest(path: Path, payload: dict) -> dict:
    desired = dict(payload)
    desired["manifest_fingerprint"] = payload_fingerprint(payload)
    if path.exists():
        existing = json.loads(path.read_text(encoding="utf-8"))
        if existing != desired:
            raise ValueError(
                f"existing manifest does not match the requested experiment: {path}. "
                "Use a new output root."
            )
        return existing
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(desired, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return desired


def write_stage_marker(
    marker: Path,
    manifest_fingerprint: str,
    stage: str,
    inputs: list[Path],
    outputs: list[Path],
) -> None:
    missing_inputs = [str(path) for path in inputs if not path.is_file()]
    if missing_inputs:
        raise ValueError(f"stage {stage} is missing required inputs: {missing_inputs}")
    missing = [str(path) for path in outputs if not path.is_file()]
    if missing:
        raise ValueError(f"stage {stage} did not produce required outputs: {missing}")
    payload = {
        "manifest_fingerprint": manifest_fingerprint,
        "stage": stage,
        "inputs": {
            str(path.resolve()): sha256_file(path)
            for path in inputs
        },
        "outputs": {
            str(path.resolve()): sha256_file(path)
            for path in outputs
        },
    }
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def validate_stage_marker(
    marker: Path,
    manifest_fingerprint: str,
    stage: str,
    inputs: list[Path],
    outputs: list[Path],
) -> None:
    if not marker.is_file():
        raise ValueError(f"stage marker is missing: {marker}")
    payload = json.loads(marker.read_text(encoding="utf-8"))
    if payload.get("manifest_fingerprint") != manifest_fingerprint:
        raise ValueError(f"stage marker has the wrong manifest fingerprint: {marker}")
    if payload.get("stage") != stage:
        raise ValueError(f"stage marker has the wrong stage identity: {marker}")
    expected_inputs = {str(path.resolve()) for path in inputs}
    recorded_inputs = payload.get("inputs", {})
    if set(recorded_inputs) != expected_inputs:
        raise ValueError(f"stage marker input set does not match: {marker}")
    for path in inputs:
        resolved = str(path.resolve())
        if not path.is_file():
            raise ValueError(f"recorded stage input is missing: {path}")
        if sha256_file(path) != recorded_inputs[resolved]:
            raise ValueError(f"recorded stage input hash changed: {path}")
    expected_paths = {str(path.resolve()) for path in outputs}
    recorded = payload.get("outputs", {})
    if set(recorded) != expected_paths:
        raise ValueError(f"stage marker output set does not match: {marker}")
    for path in outputs:
        resolved = str(path.resolve())
        if not path.is_file():
            raise ValueError(f"recorded stage output is missing: {path}")
        if sha256_file(path) != recorded[resolved]:
            raise ValueError(f"recorded stage output hash changed: {path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    for command in ("mark-stage", "validate-stage"):
        subparser = subparsers.add_parser(command)
        subparser.add_argument("--marker", required=True, type=Path)
        subparser.add_argument("--manifest-fingerprint", required=True)
        subparser.add_argument("--stage", required=True)
        subparser.add_argument("--input", action="append", default=[], type=Path)
        subparser.add_argument("--output", action="append", required=True, type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.command == "mark-stage":
        write_stage_marker(args.marker, args.manifest_fingerprint, args.stage, args.input, args.output)
    else:
        validate_stage_marker(args.marker, args.manifest_fingerprint, args.stage, args.input, args.output)


if __name__ == "__main__":
    main()
