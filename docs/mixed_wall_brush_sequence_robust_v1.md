# Mixed Wall-Brush Sequence-Robust v1

## Scope

Task:

```text
Isaac-Motion-Tracking-Mixed-Clean-Commanded-Wall-Brush-NoWallCollision-DreamControl-KimodoFingertip-SequenceRobust-v1
```

This task fine-tunes the current 994D command-conditioned mixed DAgger policy
without changing its 27D action contract. The default warm start is
`mixed_clean_commanded_two_teacher_dagger_epsfixed_round1_20260710/model_0.pt`.
The same checkpoint is also used as the frozen stability-action anchor.

The task samples all stroke references at the initial episode reset. Its native
sequence runtime resolves current and future observations across stroke
boundaries, advances reference bookkeeping through an interval event, and ends
the episode only after the sampled sequence length. Intermediate handoffs do not
write root or joint state. The handoff replay buffer can restore a previously
captured physical state only at the start of a later episode.

Each environment samples its active prior IDs without replacement. During the
last 0.4 seconds before a cross-axis handoff, the existing 2D H/V command blends
toward the next stroke while the future-reference terms cross the same boundary;
the observation remains 994D. Live handoffs retain action and brush-tip
smoothness histories. Replay entries additionally preserve all articulation
joints, sequence-origin stability baselines, and those histories. Stroke success
buffers reset at a reference handoff without resetting physics. Completion
reward rates are gated by the existing contact, row, coverage, and ordered-anchor
success test and are suppressed on a simultaneous fall termination.

## Curriculum Wrapper

`Training/scripts/workstation_finetune_mixed_wall_brush_sequence_robust.sh`
launches exactly one selected stage:

| Stage | Stroke range | Random-phase ratio | Handoff replay ratio |
| --- | --- | --- | --- |
| 1 | 1 | 0.20 | 0.00 |
| 2 | 2 | 0.25 | 0.20 |
| 3 | 3 | 0.30 | 0.35 |
| 4 | 5-6 | 0.35 | 0.50 |

Observation corruption defaults to `true`. The wrapper passes all four controls
as Hydra overrides:

```text
env.sequence_min_strokes
env.sequence_max_strokes
env.sequence_random_phase_reset_ratio
env.handoff_buffer_reset_ratio
env.observations.policy.enable_corruption
```

Every resume resets the optimizer and iteration counter, freezes observation
normalization, resets actor action standard deviation to `0.003`, and requires
`--no_init_at_random_ep_len`. One invocation does not auto-chain into the next
stage, so no long curriculum starts implicitly.

From `/project/huyue/src/DreamControl/Training`, inspect stage 1 without starting
Isaac Sim or training:

```bash
DRY_RUN=1 bash scripts/workstation_finetune_mixed_wall_brush_sequence_robust.sh 1 4096 500 mixed_sequence_robust_v1_stage1
```

Start one stage manually. Each command below independently warm-starts the
current mixed DAgger `model_0.pt` unless positional arguments 5 and 6 select a
different run and checkpoint:

```bash
bash scripts/workstation_finetune_mixed_wall_brush_sequence_robust.sh 1 4096 500 mixed_sequence_robust_v1_stage1
bash scripts/workstation_finetune_mixed_wall_brush_sequence_robust.sh 2 4096 500 mixed_sequence_robust_v1_stage2
bash scripts/workstation_finetune_mixed_wall_brush_sequence_robust.sh 3 4096 500 mixed_sequence_robust_v1_stage3
bash scripts/workstation_finetune_mixed_wall_brush_sequence_robust.sh 4 4096 500 mixed_sequence_robust_v1_stage4
```

To continue stage 2 from an accepted stage 1 checkpoint instead of the original
DAgger checkpoint:

```bash
bash scripts/workstation_finetune_mixed_wall_brush_sequence_robust.sh \
  2 4096 500 mixed_sequence_robust_v1_stage2 \
  "$STAGE1_LOAD_RUN" model_499.pt
```

Override reset exposure or corruption without editing the wrapper:

```bash
SEQUENCE_RANDOM_PHASE_RESET_RATIO=0.40 \
HANDOFF_BUFFER_RESET_RATIO=0.60 \
OBSERVATION_CORRUPTION=false \
bash scripts/workstation_finetune_mixed_wall_brush_sequence_robust.sh \
  4 4096 500 mixed_sequence_robust_v1_stage4_custom
```

## Native Runtime Smoke

The checkpoint-driven smoke creates the new task directly and runs three
independent cases with fixed sequence lengths 1, 2, and 3. Each case gets one
initial task reset. The smoke only changes `sequence_lengths` after that reset;
all intermediate reference advancement and termination remain inside the task's
native sequence runtime. It does not import the old sequence evaluator and does
not perform an external reference-clock reset at a handoff.

The default eight steps per stroke keep this bounded. This checks runtime
integration, finite tensors, dimensions, stroke-index progression, early done,
unique active prior IDs, and absence of intermediate resets. It is not a
brush-quality evaluation.

```bash
/project/huyue/envs/dreamcontrol_train/bin/python \
  scripts/reinforcement_learning/rsl_rl/smoke_wall_brush_sequence_robust.py \
  --headless \
  --device cuda:0 \
  --checkpoint logs/rsl_rl/g1/mixed_clean_commanded_two_teacher_dagger_epsfixed_round1_20260710/model_0.pt \
  --prior_file /project/huyue/src/TrajGen/sample/Wall_Brush_Mixed_102H_108V_20260708/wall_brush_mixed_102h_108v_prior_references_dreamcontrol_staged250_visual_source_v1.npz \
  --output /project/huyue/logs/wall_brush/smoke/sequence_robust_v1_native.json
```

The JSON top level reports `observation_dim`, `action_dim`,
`max_stroke_index`, total `steps`, `early_done`, `finite_observations`,
`finite_actions`, `unique_motion_ids`, and
`no_reset_between_intermediate_strokes`, plus one record for each sequence
length. `status=ok` requires all three cases to complete, use unique active prior
IDs, and reach their final native stroke index without an intermediate reset. It
also hard-gates the inherited policy contract at exactly 994 observation
dimensions and 27 action dimensions; internally consistent but different
dimensions fail.

## Validation

The local workflow contract is dependency-light and does not launch Isaac Sim:

```bash
python3 -m unittest \
  Training/source/isaaclab_tasks/test/test_wall_brush_sequence_workflow.py
```
