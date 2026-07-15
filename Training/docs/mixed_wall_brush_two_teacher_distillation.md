# Mixed Horizontal and Vertical Wall-Brush Policy

This route distills the successful horizontal and vertical full-body policies into one command-conditioned policy.
It does not use the failed randomized mixed task or resume its checkpoint.

## Task Contract

- Task: `Isaac-Motion-Tracking-Mixed-Clean-Commanded-Wall-Brush-NoWallCollision-DreamControl-KimodoFingertipVelocityMatchedAntiJitter-v0`
- Priors: 102 horizontal followed by 108 vertical motions
- Observation: the successful 992D policy observation plus a 2D one-hot axis command
- Action: 27D full-body joint position action
- Physics/reward/reset: inherited unchanged from the successful velocity-matched anti-jitter task
- Episode: 10 seconds, 500 policy steps
- Robot: KIMODO clean single-articulation G1 USD with an unlocked root

## Pipeline

Collect each teacher only in its own successful task:

```bash
bash scripts/workstation_collect_wall_brush_distillation_teachers.sh \
  /project/huyue/logs/wall_brush/distillation/teachers_clean_20260710
```

Distill the initial 994D student:

```bash
bash scripts/workstation_train_wall_brush_distilled_student.sh \
  /project/huyue/logs/wall_brush/distillation/teachers_clean_20260710 \
  mixed_clean_commanded_two_teacher_distilled_epsfixed_20260710 \
  100
```

Collect one DAgger round with 25 percent teacher action blending:

```bash
bash scripts/workstation_collect_wall_brush_dagger.sh \
  /project/huyue/logs/wall_brush/distillation/dagger_epsfixed_round1_20260710
```

Distill the aggregated student:

```bash
bash scripts/workstation_train_wall_brush_distilled_student.sh \
  /project/huyue/logs/wall_brush/distillation/dagger_epsfixed_round1_20260710 \
  mixed_clean_commanded_two_teacher_dagger_epsfixed_round1_20260710 \
  100
```

Evaluate all 210 priors:

```bash
bash scripts/workstation_eval_mixed_clean_commanded_wall_brush.sh \
  logs/rsl_rl/g1/mixed_clean_commanded_two_teacher_dagger_epsfixed_round1_20260710/model_0.pt \
  /project/huyue/logs/wall_brush/eval/mixed_clean_commanded_two_teacher_dagger_epsfixed_round1_eval210_20260710.json
```

The validated checkpoint and its complete deterministic evaluation are also
preserved in the repository at:

```text
Training/checkpoints/wall_brush/mixed_clean_commanded_210/model_0.pt
Training/checkpoints/wall_brush/mixed_clean_commanded_210/eval210.json
Training/checkpoints/wall_brush/mixed_clean_commanded_210/eval210.csv
```

## Verified Result

- DreamControl-style success: 209/210
- Horizontal: 101/102
- Vertical: 108/108
- Survival: 209/210
- Training milestone: 207/210
- Strict acceptance: 180/210
- Only task failure: horizontal prior 36, torso-angle termination at step 428
- Other training-milestone failures: priors 46 and 93

## Compatibility Detail

RSL-RL 5 empirical normalization is `(observation - mean) / (std + 0.01)`. The `0.01` epsilon is part of the
policy function and must be included in offline distillation, checkpoint expansion, and direct teacher inference.
Omitting it produced invalid students and invalid DAgger labels despite low offline losses.

Do not use these invalid checkpoints as baselines:

- `mixed_clean_commanded_two_teacher_distilled_20260710`
- `mixed_clean_commanded_two_teacher_dagger_round1_20260710`

Both were created before the RSL-RL normalization epsilon was reproduced exactly.
