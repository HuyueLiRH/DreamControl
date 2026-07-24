# Vertical Wall Brush Velocity-Matched Pipeline

This route trains the corrected KIMODO G1 to brush one vertical column from
bottom to top. It is separate from the accepted102 horizontal task while
reusing the same full-body, root-unlocked velocity-matched controller.

## Task Contract

- Task id: `Isaac-Motion-Tracking-Vertical-Wall-Brush-NoWallCollision-DreamControl-KimodoFingertipVelocityMatchedAntiJitter-v0`
- Full-body action: 27 DoF
- Root: unlocked
- Episode: 10 s, 500 control steps
- Brush link: `right_wrist_yaw_link`
- Brush tip: KIMODO link-local fingertip offset `(0.1733, 0.0075, 0.0102)`
- Stroke axis: vertical
- Stroke direction: bottom to top
- Training wall: virtual, without physical wall collision

The robot uses the corrected KIMODO G1 USD packaged by the horizontal success
route. At runtime the training wrapper prepares the single-articulation clean
USD with `prepare_kimodo_g1skel34_clean_usd.py`.

## Prior Dataset

```text
/project/huyue/src/TrajGen/sample/Wall_Brush_OneColumn_108_20260630/wall_brush_one_column_108_prior_references_dreamcontrol_staged250_visual_source_v1.npz
```

The bundle contains 108 reviewed staged motions at 250 frames and 25 Hz.

## Training

The original policy was trained from scratch for 20,000 iterations:

```bash
cd /project/huyue/src/DreamControl/Training
bash scripts/workstation_vertical_wall_brush_kimodo_velocity_matched_fromscratch_train.sh \
  8192 \
  20000 \
  vertical_wall_brush_onecolumn108_velocitymatched_fromscratch_8192env_20000iter_20260706
```

Source run:

```text
/project/huyue/src/DreamControl/Training/logs/rsl_rl/g1/2026-07-06_09-21-10-Vertical-Wall-Brush-NoWallCollision-DreamControl-KimodoFingertipVelocityMatchedAntiJitter-a_vertical_wall_brush_onecolumn108_velocitymatched_fromscratch_8192env_20000iter_20260706/model_19999.pt
```

The published `model_29998.pt` is the selected continuation checkpoint after
another 10,000 iterations:

```text
/project/huyue/src/DreamControl/Training/logs/rsl_rl/g1/2026-07-07_11-04-42-Vertical-Wall-Brush-NoWallCollision-DreamControl-KimodoFingertipVelocityMatchedAntiJitter-a_vertical_wall_brush_onecolumn108_model19999_continue10000_jittertrend_20260707/model_29998.pt
```

Checkpoint SHA256:

```text
91f571e68457453a6d1cd78421ce036c544f59fb8ea40313c7f48a5bbbd55232
```

## Deterministic Eval

Use `eval_wall_brush_policy_102prior.py` with `--num_envs 108` and
`--num_steps 500`, the vertical task id, the vertical prior, and the KIMODO
fingertip arguments used by the horizontal route.

Published eval artifacts:

```text
Training/checkpoints/wall_brush/velocitymatched_vertical108/vertical_onecolumn108_model29998_eval.json
Training/checkpoints/wall_brush/velocitymatched_vertical108/vertical_onecolumn108_model29998_eval.csv
```

Result:

- DreamControl-style success: `108/108`
- Survival: `108/108`
- Training milestone pass: `108/108`
- Strict target pass: `107/108`
- Wall contact terminations: `0`
- Self-collision terminations: `0`
- Torso-below terminations: `0`
- Torso-angle terminations: `0`
- Mean wall-x error: `0.004424 m`
- Mean row-yz error: `0.008164 m`
- Mean reference error: `0.009612 m`
- Max foot slip: `0.025116 m`
- Mean brush-tip accel: `0.372753 m/s^2`
- Mean brush-tip jerk: `30.323976 m/s^3`

This checkpoint is the preserved vertical expert. The later mixed horizontal
plus vertical random-phase experiment is a separate route and is not included
in this package.
