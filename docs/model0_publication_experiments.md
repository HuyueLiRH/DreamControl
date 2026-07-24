# Mixed Wall-Brush Publication Experiments

This experiment matrix extends the preserved `model_0.pt` route without
changing the robot asset, motion priors, task rewards, action space, or
deterministic evaluator.

## Questions

1. Is BC plus DAgger reproducible across training seeds 7, 42, and 123?
2. Does the explicit horizontal/vertical command improve the final student?
3. Do the four future reference snapshots improve the final student?
4. Does a second DAgger round improve closed-loop execution beyond round one?

## Controlled matrix

| Variant | Observation ablation | DAgger rounds | Seeds |
|---|---|---|---|
| full | none | 0, 1, 2 | 7, 42, 123 |
| controlled_no_direction | command dimensions 992:994 | 1 | 7, 42, 123 |
| controlled_no_future | future-reference dimensions 268:980 | 1 | 7, 42, 123 |

All runs use trajectory split seed 42. The actor is initialized from the same
horizontal specialist by design, so seeds 7, 42, and 123 measure optimization
variance through minibatch ordering rather than random initialization. The
complete priors assigned to training and validation remain fixed. DAgger
collection and deterministic evaluation use fixed seed 7.

Both controlled ablations train on the exact `full/seed_N/round1_dataset`
artifact for the matching seed. They do not collect separate policy-dependent
DAgger states. This keeps the teacher labels, state distribution, split, actor
template, optimizer seed, and evaluator fixed while changing only the masked
observation features.

The masked features are zeroed before normalization and their first-layer
actor weights are forced to zero. The saved checkpoint therefore cannot use
those features during evaluation.

Every checkpoint is evaluated with the same 210-prior deterministic protocol:
500 control steps, observation corruption disabled, no action smoothing,
the virtual no-collision wall, and the calibrated KIMODO fingertip point.

## Launch

```bash
cd /project/huyue/src/DreamControl/Training
nohup bash scripts/workstation_run_mixed_wall_brush_publication_matrix.sh \
  /project/huyue/logs/wall_brush/publication_matrix_v2_20260723 \
  > /project/huyue/logs/wall_brush/publication_matrix_v2_20260723.log 2>&1 &
```

The wrapper is resumable only when the immutable experiment manifest matches.
Each completed stage records the manifest fingerprint and SHA256 of every
required output. A changed, missing, or untracked artifact aborts the run
instead of silently mixing evidence from different experiments.
The final outputs are `runs.csv`, `summary.csv`, and `summary.json`.

## Interpretation limits

- Evaluation seeds are not training seeds. Only the matrix above supports
  training-seed statistics.
- The 210 priors remain an in-distribution regression set.
- Round two contains all base, round-one, and round-two labels, so improvements
  combine additional DAgger states with a larger unique dataset.
- Held-out interpolation, observation-noise sensitivity, and continuous
  no-reset execution remain separate protocols.
