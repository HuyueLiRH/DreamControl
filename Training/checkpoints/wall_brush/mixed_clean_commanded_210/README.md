# Mixed Horizontal and Vertical Wall-Brush Checkpoint

This directory preserves the validated command-conditioned wall-brush policy and
its deterministic evaluation artifacts. The policy was distilled from the
successful 102-motion horizontal and 108-motion vertical specialists, then
corrected with one DAgger round.

## Contract

- Task: `Isaac-Motion-Tracking-Mixed-Clean-Commanded-Wall-Brush-NoWallCollision-DreamControl-KimodoFingertipVelocityMatchedAntiJitter-v0`
- Observation: 992D reference-conditioned policy observation plus a 2D one-hot
  horizontal/vertical command
- Action: 27D full-body joint-position target
- Robot: unlocked-root KIMODO clean single-articulation G1
- Episode: 10 seconds, 500 policy steps
- Evaluation: deterministic, observation corruption disabled
- Reference bundle: 102 horizontal motions followed by 108 vertical motions

## Preserved Result

- Broad task success: 209/210 (99.52%)
- Survival: 209/210 (99.52%)
- Training milestone: 207/210 (98.57%)
- Strict acceptance: 180/210 (85.71%)
- Horizontal broad success: 101/102
- Vertical broad success: 108/108
- Only broad failure: horizontal prior 36, torso-angle termination at step 428

The checkpoint SHA-256 is:

```text
64e5b0b7bf092b2b3b60e31cd6f7c361cd989cfa54a4a22822ff751ae5ce023d  model_0.pt
```

## Files

- `model_0.pt`: final DAgger-corrected command-conditioned policy
- `eval210.json` and `eval210.csv`: complete deterministic 210-prior evaluation
- `distillation_report.json`: final supervised distillation report
- `dagger_report.json`: DAgger collection and aggregation report
- `continuous_evals/`: no-reset horizontal, mixed-direction, and reliability-gated
  continuous execution audits

The source and reproduction commands are documented in
`Training/docs/mixed_wall_brush_two_teacher_distillation.md`.
