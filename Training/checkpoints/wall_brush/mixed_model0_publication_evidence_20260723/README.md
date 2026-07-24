# Mixed Model-0 Publication Evidence

This directory contains the compact, paper-facing evidence package for the
command-conditioned horizontal/vertical wall-brush student. Large generated
checkpoints, DAgger datasets, and per-run simulator logs remain on the
workstation and are intentionally not duplicated here.

## Registered policy

The held-out and continuous-sequence protocols use:

```text
publication_matrix_v2_20260723/full/seed_42/round1/model_0.pt
```

Its actor state is an exact tensor-for-tensor reproduction of the historical
mixed `model_0.pt`. The checkpoint containers have different hashes because
the reproduced checkpoint includes updated provenance metadata. See
`model0_equivalence.json`.

## Main results

- BC strict success: `10.0% +/- 0.8%`.
- BC + DAgger-1 strict success: `85.7% +/- 0.5%`.
- BC + DAgger-2 strict success: `91.6% +/- 0.7%`.
- Removing the direction one-hot has no material effect: `85.6% +/- 1.8%`.
- Removing future references causes complete failure: `0.0%`.
- In-range interpolation: `40/40` strict successes, split evenly across
  horizontal and vertical probes.
- Continuous no-reset execution: `9/30` broad and `3/30` strict complete-chain
  successes.
- Direction-switch handoffs have a mean action jump of `5.507`, compared with
  `2.764` for same-direction handoffs.

The evidence supports single-stroke mixed-skill distillation and closed-loop
DAgger correction. It does not support a claim of reliable autonomous
whole-wall coverage without sequence-robust training or a transition policy.

## Files

- `paper_evidence_tables.md`: paper-ready tables and failure analysis.
- `paper_evidence.json`: machine-readable tables, confidence intervals, and
  interpretation limits.
- `matrix_summary.{json,csv}`: three-seed BC/DAgger/ablation aggregation.
- `paired_comparisons.csv`: per-seed paired exact McNemar tests.
- `matrix_manifest.json`: immutable matrix inputs and source hashes.
- `evidence_audit.json`: independent artifact and lineage audit.
- `model0_equivalence.json`: historical/reproduced actor equivalence.
- `heldout_eval40.json`: all 40 in-range interpolation evaluations.
- `heldout_run_manifest.json`: held-out checkpoint and dataset hashes.
- `sequence_suite.json`: registered 30-sequence protocol.
- `sequence_runs.csv`: one row per complete no-reset sequence.
- `sequence_summary.{json,csv}`: grouped sequence results and provenance.

## Reproduction entry points

```text
Training/scripts/workstation_run_mixed_wall_brush_publication_matrix.sh
Training/scripts/workstation_eval_mixed_wall_brush_heldout_suite.sh
Training/scripts/workstation_eval_mixed_wall_brush_sequence_suite.sh
Training/scripts/analysis/audit_wall_brush_publication_matrix.py
Training/scripts/analysis/build_wall_brush_paper_evidence_report.py
```
