# Wall-brush task planner

This layer plans rectangular wall coverage and dispatches only the two validated
single-axis experts. It does not train a policy and does not use the failed
mixed-210 checkpoint.

## Validated experts

| Axis | Task | Checkpoint | Full deterministic baseline |
|---|---|---|---|
| Horizontal | `Isaac-Motion-Tracking-Wall-Brush-NoWallCollision-DreamControl-KimodoFingertipVelocityMatchedAntiJitter-v0` | `Training/checkpoints/wall_brush/velocitymatched_accepted102/model_19999.pt` | 102/102 |
| Vertical | `Isaac-Motion-Tracking-Vertical-Wall-Brush-NoWallCollision-DreamControl-KimodoFingertipVelocityMatchedAntiJitter-v0` | `Training/checkpoints/wall_brush/velocitymatched_vertical108/model_29998.pt` | 108/108; strict 107/108 |

The dispatcher always selects an expert from the stroke axis and then matches
the requested wall-plane geometry to a prior from that expert's manifest.

## Interfaces

`RectangleRegion` is the high-level input. It contains the wall plane, YZ
bounds, brush width, overlap, orientation, and start side.

`StrokeCommand` is the execution boundary. Each command records:

- planned and matched wall geometry;
- selected axis, task id, checkpoint, prior file, prior id, and prior name;
- stable stroke and region ids.

The NPZ manifests are recovered from `dreamcontrol_true_wall_points`,
`patch_params`, `constraint_frames`, and stage metadata. They are stored beside
the checkpoints:

- `Training/checkpoints/wall_brush/velocitymatched_accepted102/accepted102_prior_manifest.json`
- `Training/checkpoints/wall_brush/velocitymatched_vertical108/vertical108_prior_manifest.json`

## Offline workflow

Generate or refresh a manifest from the source NPZ:

```bash
python Training/scripts/wall_brush_task_planner.py manifest \
  --npz /path/to/prior.npz \
  --axis horizontal \
  --output /path/to/horizontal_manifest.json
```

Plan one or more regions and render the coverage map:

```bash
python Training/scripts/wall_brush_task_planner.py plan \
  --input planner_input.json \
  --output planner.json \
  --svg coverage.svg
```

Validate every filesystem, task, checkpoint, and prior resolution without
starting Isaac Sim:

```bash
python Training/scripts/wall_brush_task_planner.py dry-run \
  --plan planner.json \
  --repo-root "$PWD" \
  --registered-task-id "$HORIZONTAL_TASK" \
  --registered-task-id "$VERTICAL_TASK" \
  --output dry_run.json
```

After deterministic evaluation, bind per-prior metrics back to every planned
stroke:

```bash
python Training/scripts/wall_brush_task_planner.py report \
  --plan planner.json \
  --horizontal-eval horizontal_eval.json \
  --vertical-eval vertical_eval.json \
  --dry-run dry_run.json \
  --chain-report no_reset_h_to_v.json \
  --chain-report no_reset_v_to_h.json \
  --video mixed=mixed.mp4 \
  --output execution_report.json
```

## Execution and transition policy

`eval_wall_brush_policy_102prior.py --prior_ids ...` deterministically evaluates
the exact planned prior ids. `eval_wall_brush_policy_chain.py` loads the two
validated checkpoints and switches expert and prior without resetting root or
joint state.

Direct chaining is permitted only when the readiness gate passes root height,
torso uprightness, root/joint error to the next prior, and brush-tip error. If
it fails, the dispatcher must use the retained fallback controller:

1. `recover_to_stand`
2. `stabilize`
3. `reposition_to_next_prior_start`
4. `handoff`

The handoff additionally requires stable feet and no illegal collision. The
first action discontinuity must remain monitored even when the geometric state
gate passes.

## Acceptance

Do not infer success from reward or video. Per-stroke acceptance comes from the
deterministic evaluator: survival, training milestone, strict target, ordered
anchors, row coverage, wall/self-collision termination counts, torso
termination counts, root stability, and foot slip. The final report also
records geometric coverage and out-of-bounds painted area.

Run the planner tests with:

```bash
python -m unittest \
  Training.source.isaaclab_tasks.test.test_wall_brush_task_planner
```
