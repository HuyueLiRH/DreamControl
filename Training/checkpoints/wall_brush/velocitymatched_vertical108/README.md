# Velocity-Matched Vertical108 Wall-Brush Checkpoint

Recommended checkpoint:

```text
model_29998.pt
```

SHA256:

```text
91f571e68457453a6d1cd78421ce036c544f59fb8ea40313c7f48a5bbbd55232
```

Task:

```text
Isaac-Motion-Tracking-Vertical-Wall-Brush-NoWallCollision-DreamControl-KimodoFingertipVelocityMatchedAntiJitter-v0
```

Training prior:

```text
/project/huyue/src/TrajGen/sample/Wall_Brush_OneColumn_108_20260630/wall_brush_one_column_108_prior_references_dreamcontrol_staged250_visual_source_v1.npz
```

The checkpoint was produced by a 20,000-iteration from-scratch run followed by
a 10,000-iteration continuation from `model_19999.pt`.

Included deterministic eval artifacts:

```text
vertical_onecolumn108_model29998_eval.json
vertical_onecolumn108_model29998_eval.csv
```

Key eval result:

- DreamControl-style success: `108/108`
- Survival: `1.0`
- Training milestone pass: `108/108`
- Strict target pass: `107/108`
- Illegal wall contact/self-collision/torso terminations: `0`
- Max foot slip: `0.025116 m`
- Mean reference error: `0.009612 m`
- Mean brush-tip accel: `0.372753 m/s^2`
- Mean brush-tip jerk: `30.323976 m/s^3`

See `docs/vertical_wall_brush_velocitymatched_pipeline.md` for the full route.
