# Mixed Wall-Brush Paper Evidence

## BC and DAgger

| Method | Broad success (%) | Strict success (%) | Survival (%) | Tip error (mm) | Tip jerk (m/s^3) | Foot slip (mm) | Torso p95 ang. vel. (rad/s) |
|---|---|---|---|---|---|---|---|
| BC | 32.9 +/- 3.0 | 10.0 +/- 0.8 | 32.2 +/- 2.4 | 40.4 +/- 2.0 | 132.34 +/- 14.14 | 974.8 +/- 207.3 | 6.60 +/- 2.63 |
| BC + DAgger-1 | 99.5 +/- 0.0 | 85.7 +/- 0.5 | 99.5 +/- 0.0 | 10.7 +/- 0.2 | 13.56 +/- 0.95 | 40.6 +/- 0.4 | 0.51 +/- 0.13 |
| BC + DAgger-2 | 100.0 +/- 0.0 | 91.6 +/- 0.7 | 100.0 +/- 0.0 | 10.6 +/- 0.2 | 12.17 +/- 0.18 | 39.9 +/- 0.3 | 0.25 +/- 0.00 |

Values are mean +/- standard deviation across optimization seeds 7, 42, and 123.

## Controlled Observation Ablations

| Method | Broad success (%) | Strict success (%) | Survival (%) | Tip error (mm) | Tip jerk (m/s^3) | Foot slip (mm) | Torso p95 ang. vel. (rad/s) |
|---|---|---|---|---|---|---|---|
| Full, DAgger-1 | 99.5 +/- 0.0 | 85.7 +/- 0.5 | 99.5 +/- 0.0 | 10.7 +/- 0.2 | 13.56 +/- 0.95 | 40.6 +/- 0.4 | 0.51 +/- 0.13 |
| No direction command | 99.5 +/- 0.0 | 85.6 +/- 1.8 | 99.5 +/- 0.0 | 10.8 +/- 0.2 | 13.99 +/- 1.35 | 40.9 +/- 0.4 | 0.52 +/- 0.13 |
| No future references | 0.0 +/- 0.0 | 0.0 +/- 0.0 | 0.0 +/- 0.0 | 321.9 +/- 284.7 | 1167.32 +/- 1011.20 | 817.3 +/- 710.5 | 4.19 +/- 3.68 |

The ablations use the same full-policy DAgger-1 state/action dataset for each matching seed.

## In-Range Interpolation

Checkpoint: `/project/huyue/logs/wall_brush/publication_matrix_v2_20260723/full/seed_42/round1/model_0.pt`

| Axis | Motions | Broad success (%) | Strict success (%) | Survival (%) | Tip error (mm) | Tip jerk (m/s^3) | Foot slip (mm) |
|---|---|---|---|---|---|---|---|
| Horizontal | 20 | 100.0 | 100.0 | 100.0 | 12.1 | 14.27 | 10.8 |
| Vertical | 20 | 100.0 | 100.0 | 100.0 | 9.0 | 9.80 | 10.4 |
| Overall | 40 | 100.0 | 100.0 | 100.0 | 10.5 | 12.03 | 10.6 |

These motions are interpolated target-parameter probes inside the training envelope.

## Continuous No-Reset Sequences

Checkpoint: `/project/huyue/logs/wall_brush/publication_matrix_v2_20260723/full/seed_42/round1/model_0.pt`

| Pattern | Sequences | Broad chain (%) | Strict chain (%) | No reset (%) | Smooth handoff (%) | Mean max action jump |
|---|---|---|---|---|---|---|
| HHH | 5 | 20.0 | 20.0 | 100.0 | 20.0 | 3.967 |
| HVH | 5 | 40.0 | 0.0 | 100.0 | 0.0 | 8.575 |
| HVHVHV | 5 | 0.0 | 0.0 | 100.0 | 0.0 | 13.749 |
| VHV | 5 | 40.0 | 0.0 | 100.0 | 0.0 | 2.739 |
| VVV | 5 | 80.0 | 40.0 | 100.0 | 20.0 | 0.772 |
| random6 | 5 | 0.0 | 0.0 | 100.0 | 0.0 | 14.792 |

The statistical unit is one complete sequence, not one stroke.

## Continuous Failure Analysis

Overall broad chain success: 30.0% (9/30); strict chain success: 10.0% (3/30).

| Stroke index | Samples | Broad success (%) | Strict success (%) | Mean action jump |
|---|---|---|---|---|
| 1 | 30 | 100.0 | 100.0 | 0.000 |
| 2 | 30 | 70.0 | 56.7 | 1.621 |
| 3 | 30 | 43.3 | 30.0 | 4.551 |
| 4 | 10 | 40.0 | 40.0 | 9.041 |
| 5 | 10 | 70.0 | 70.0 | 7.248 |
| 6 | 10 | 80.0 | 80.0 | 5.706 |

| Handoff | Count | Mean action jump | p95 | Max |
|---|---|---|---|---|
| same direction | 33 | 2.764 | 12.331 | 14.658 |
| direction switch | 57 | 5.507 | 15.449 | 15.829 |
