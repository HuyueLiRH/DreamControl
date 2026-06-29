# Velocity-Matched Accepted102 Wall-Brush Checkpoint

Checkpoint:

```text
model_19999.pt
```

Source run:

```text
/project/huyue/src/DreamControl/Training/logs/rsl_rl/g1/2026-06-26_13-13-53-Wall-Brush-NoWallCollision-DreamControl-KimodoFingertipVelocityMatchedAntiJitter-a_accepted102_velocitymatched_fromscratch_8192env_20000iter_20260626
```

Task:

```text
Isaac-Motion-Tracking-Wall-Brush-NoWallCollision-DreamControl-KimodoFingertipVelocityMatchedAntiJitter-v0
```

Training prior:

```text
/project/huyue/src/TrajGen/sample/Wall_Brush_102_Accepted_20260625/wall_brush_102_prior_references_dreamcontrol_staged250_visual_source_v1.npz
```

SHA256:

```text
e017edd04524cd31c549347ca8de52a3c3c370a6368a60fa9eece3b4d0812404
```

Included deterministic eval artifacts:

```text
accepted102_velocitymatched_fromscratch_model19999_eval.json
accepted102_velocitymatched_fromscratch_model19999_eval.csv
```

Key eval result:

- DreamControl-style success: `102/102`
- Survival: `1.0`
- Training milestone pass: `102/102`
- Strict target pass: `88/102`
- Illegal wall contact/self-collision/torso terminations: `0`
- Max foot slip: `0.039236 m`
- Max brush-tip speed: `0.101561 m/s`
- Max brush-tip accel: `1.918793 m/s^2`
- Max brush-tip jerk: `87.818817 m/s^3`

See `docs/wall_brush_velocitymatched_pipeline.md` for the full pipeline.
