# Workstation Research Delta

This directory preserves the DreamControl wall-brush files that were present on
workstation1 but not included in the first local Git snapshot. The workstation
copy at `/project/huyue/src/DreamControl` is a synchronized source tree rather
than a Git checkout, so the source and result files were collected explicitly.

## Added research components

- mixed-prior and held-out probe builders;
- continuous wall-area planner and prior builder;
- paper sequence exporter;
- TMR/FID rollout exporter and analysis script;
- multi-seed observation-noise robustness evaluator;
- raw FID embeddings/rollouts and nine robustness evaluation runs.

## Preserved summaries

- TMR/FID, policy versus matched prior: 0.22558 overall, 0.32417 horizontal,
  and 0.16069 vertical. These are within-study SOMA30-encoder values and are not
  directly comparable to native HumanML3D or SOMA generation FID.
- Clean broad success: 99.52%; strict acceptance: 85.71%.
- Noise scale 0.25, three-seed mean: 99.37% broad success and 80.95% strict
  acceptance.
- Noise scale 0.50, three-seed mean: 96.35% broad success and 40.32% strict
  acceptance.
- Noise scale 1.00, three-seed mean: 64.92% broad success and 0% strict
  acceptance.

## Files

- `bc_dagger_tmr_fid_success209.json`: complete TMR/FID report
- `robustness_summary.json`: clean and three-seed aggregate robustness metrics
- `robustness_runs.csv`: compact per-run robustness table
- `raw_workstation_delta.tgz`: original source/result bundle recovered from the
  workstation, stored through Git LFS

Archive SHA-256:

```text
bbf6069d892665dee5c013aaa177a38412f1b34dded514e0bce9d6a102cfcb70  raw_workstation_delta.tgz
```
