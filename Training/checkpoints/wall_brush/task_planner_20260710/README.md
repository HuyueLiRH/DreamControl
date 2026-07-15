# Wall-Brush Task-Planner Evaluation Snapshot

This directory preserves the planning and no-reset execution evidence produced
with the final command-conditioned mixed policy and used to define the current
reliability gate. The policy checkpoint and its 210-prior evaluation are stored
on the companion `agent/mixed-wall-brush-research-snapshot-20260715` branch.

## Demonstrated envelope

- Five directly chained horizontal strokes completed without falling.
- The sixth horizontal stroke caused a fall.
- Two directly chained vertical strokes completed successfully.
- The third and fourth vertical strokes were outside the demonstrated envelope.
- A 0.45 m by 0.21 m request was geometrically decomposed into three stations
  and 15 strokes, but requires a separately validated repositioning controller.

## Files

- `stable_reachable_patch_auto_plan.json`: accepted five-stroke raster plan
- `stable_auto5h_eval.json`: no-reset execution result for the accepted plan
- `failed_horizontal6_eval.json`: six-horizontal-stroke boundary failure
- `failed_known3v_direct_eval.json`: direct three-vertical-stroke boundary failure
- `failed_auto4v_eval.json`: four-vertical-stroke boundary failure
- `wide_wall_three_station_plan.json`: geometric multi-station plan that is not
  yet directly executable

These artifacts are evaluation evidence, not a claim that the robot can already
reposition itself between stations.
