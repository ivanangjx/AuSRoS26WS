# AusROS Workshop Participant Commands

This README is a copy-paste command runbook for the Isaac Sim 5.1 workshop branch.

Run commands from the repository root:

```bash
cd AusrosWS_isaac51
mkdir -p paths figures configs
```

Notes:

- Run one Isaac command at a time. Let the simulation finish or close the Isaac window before starting the next command.
- RRT generation commands may open a 2D plot window. Close the plot window to return to the terminal.
- Most Isaac commands use the workshop defaults:
  - warmup steps: `120`
  - max steps: `5000`

---

## 1. Pretrained Policy Demo

This first demo is the manual Isaac Sim / pretrained policy introduction.

```bash
isaacsim
```

Use this section to show that the low-level learned locomotion policy accepts velocity commands and produces legged motion.

---

## 2. Geometric RRT: Default Room

### 2.1 Generate a point-robot RRT path with no inflation

This shows what a purely geometric point robot can plan.

```bash
python rrt_2d_demo.py \
  --env envs/default_room.json \
  --seed 7 \
  --step-size 0.5 \
  --smooth-iters 100 \
  --inflation 0.00 \
  --save paths/default_room_rrt_infl0.json
```

### 2.2 Generate the normal default-room RRT path

This version uses inflation and is the path used by the execution demos below.

```bash
python rrt_2d_demo.py \
  --env envs/default_room.json \
  --seed 7 \
  --step-size 0.5 \
  --smooth-iters 100 \
  --inflation 0.60 \
  --save paths/default_room_rrt.json
```

### 2.3 Execute default-room RRT with Spot

```bash
python -u ausros_planning_locomotion_demo.py \
  --robot spot \
  --mode waypoint \
  --planner rrt \
  --follower sparse \
  --env envs/default_room.json \
  --path-file paths/default_room_rrt.json
```

### 2.4 Execute the same path with H1

```bash
python -u ausros_planning_locomotion_demo.py \
  --robot h1 \
  --mode waypoint \
  --planner rrt \
  --follower sparse \
  --env envs/default_room.json \
  --path-file paths/default_room_rrt.json
```

Teaching point: the same geometric path can execute differently when the robot policy and command limits change.

---

## 3. Sparse vs Dense Tracking: Narrow Passage

### 3.1 Generate the narrow-passage RRT path

```bash
python rrt_2d_demo.py \
  --env envs/narrow_passage.json \
  --seed 7 \
  --step-size 0.5 \
  --smooth-iters 100 \
  --inflation 0.25 \
  --save paths/narrow_passage_rrt.json
```

### 3.2 Sparse follower on narrow passage

```bash
python -u ausros_planning_locomotion_demo.py \
  --robot spot \
  --mode waypoint \
  --planner rrt \
  --follower sparse \
  --env envs/narrow_passage.json \
  --path-file paths/narrow_passage_rrt.json \
  --execution-log paths/narrow_passage_sparse_execution.json
```

### 3.3 Dense follower on the same path

```bash
python -u ausros_planning_locomotion_demo.py \
  --robot spot \
  --mode waypoint \
  --planner rrt \
  --follower dense \
  --env envs/narrow_passage.json \
  --path-file paths/narrow_passage_rrt.json \
  --execution-log paths/narrow_passage_dense_execution.json
```

### 3.4 Optional plots

```bash
python plot_geometric_rrt_execution.py \
  --env envs/narrow_passage.json \
  --path paths/narrow_passage_rrt.json \
  --execution-log paths/narrow_passage_sparse_execution.json \
  --save figures/narrow_passage_sparse_execution.png
```

```bash
python plot_geometric_rrt_execution.py \
  --env envs/narrow_passage.json \
  --path paths/narrow_passage_rrt.json \
  --execution-log paths/narrow_passage_dense_execution.json \
  --save figures/narrow_passage_dense_execution.png
```

Teaching point: the global RRT path is unchanged. The improvement comes from the local path-to-command layer.

---

## 4. Multi-Robot Comparison: Zigzag Corridor

### 4.1 Generate the zigzag RRT path

```bash
python rrt_2d_demo.py \
  --env envs/zigzag_corridor.json \
  --seed 4 \
  --step-size 0.35 \
  --smooth-iters 100 \
  --inflation 0.20 \
  --save paths/zigzag_corridor_rrt.json
```

### 4.2 Spot with dense follower

```bash
python -u ausros_planning_locomotion_demo.py \
  --robot spot \
  --mode waypoint \
  --planner rrt \
  --follower dense \
  --env envs/zigzag_corridor.json \
  --path-file paths/zigzag_corridor_rrt.json \
  --execution-log paths/zigzag_corridor_spot_dense_execution.json
```

### 4.3 H1 with sparse follower

```bash
python -u ausros_planning_locomotion_demo.py \
  --robot h1 \
  --mode waypoint \
  --planner rrt \
  --follower sparse \
  --env envs/zigzag_corridor.json \
  --path-file paths/zigzag_corridor_rrt.json \
  --execution-log paths/zigzag_corridor_h1_sparse_execution.json
```

### 4.4 ANYmal with sparse follower

```bash
python -u ausros_planning_locomotion_demo.py \
  --robot anymal \
  --mode waypoint \
  --planner rrt \
  --follower sparse \
  --env envs/zigzag_corridor.json \
  --path-file paths/zigzag_corridor_rrt.json \
  --execution-log paths/zigzag_corridor_anymal_sparse_execution.json
```

### 4.5 ANYmal with dense follower

```bash
python -u ausros_planning_locomotion_demo.py \
  --robot anymal \
  --mode waypoint \
  --planner rrt \
  --follower dense \
  --env envs/zigzag_corridor.json \
  --path-file paths/zigzag_corridor_rrt.json \
  --execution-log paths/zigzag_corridor_anymal_dense_execution.json
```

### 4.6 Optional plots

```bash
python plot_geometric_rrt_execution.py \
  --env envs/zigzag_corridor.json \
  --path paths/zigzag_corridor_rrt.json \
  --execution-log paths/zigzag_corridor_spot_dense_execution.json \
  --save figures/zigzag_corridor_spot_dense_execution.png
```

```bash
python plot_geometric_rrt_execution.py \
  --env envs/zigzag_corridor.json \
  --path paths/zigzag_corridor_rrt.json \
  --execution-log paths/zigzag_corridor_h1_sparse_execution.json \
  --save figures/zigzag_corridor_h1_sparse_execution.png
```

```bash
python plot_geometric_rrt_execution.py \
  --env envs/zigzag_corridor.json \
  --path paths/zigzag_corridor_rrt.json \
  --execution-log paths/zigzag_corridor_anymal_sparse_execution.json \
  --save figures/zigzag_corridor_anymal_sparse_execution.png
```

```bash
python plot_geometric_rrt_execution.py \
  --env envs/zigzag_corridor.json \
  --path paths/zigzag_corridor_rrt.json \
  --execution-log paths/zigzag_corridor_anymal_dense_execution.json \
  --save figures/zigzag_corridor_anymal_dense_execution.png
```

Teaching point: the same geometric path can execute differently across robot policies and robot command limits.

---

## 5. Kinodynamic RRT-Lite: Empty Room

The empty room isolates model mismatch. There are no internal obstacles, so differences between planned and executed trajectories mostly come from the analytic command model versus the learned locomotion policy.

### 5.1 Longer command primitive

```bash
python -u ausros_planning_locomotion_demo.py \
  --robot spot \
  --mode waypoint \
  --planner kino_rrt_lite \
  --env envs/empty_room.json \
  --kino-max-iters 12000 \
  --kino-step-duration 0.3 \
  --kino-dt 0.05 \
  --kino-save-plan paths/empty_room_kino_rrt_step030_default.json
```

```bash
python plot_kino_rrt_plan.py \
  --env envs/empty_room.json \
  --plan paths/empty_room_kino_rrt_step030_default.json \
  --save figures/empty_room_kino_rrt_step030_default.png
```

### 5.2 Shorter command primitive

```bash
python -u ausros_planning_locomotion_demo.py \
  --robot spot \
  --mode waypoint \
  --planner kino_rrt_lite \
  --env envs/empty_room.json \
  --kino-max-iters 12000 \
  --kino-step-duration 0.1 \
  --kino-dt 0.05 \
  --kino-save-plan paths/empty_room_kino_rrt_step010_default.json
```

```bash
python plot_kino_rrt_plan.py \
  --env envs/empty_room.json \
  --plan paths/empty_room_kino_rrt_step010_default.json \
  --save figures/empty_room_kino_rrt_step010_default.png
```

### 5.3 Calibrated analytic model

Create a simple calibration file:

```bash
cat > configs/spot_kino_calibration_yaw110.json <<'EOF'
{
  "model": "scaled_command_v1",
  "vx_scale": 1.0,
  "vy_scale": 1.0,
  "yaw_rate_scale": 1.10
}
EOF
```

Run kino-RRT-lite again with the calibrated model:

```bash
python -u ausros_planning_locomotion_demo.py \
  --robot spot \
  --mode waypoint \
  --planner kino_rrt_lite \
  --env envs/empty_room.json \
  --kino-max-iters 12000 \
  --kino-step-duration 0.1 \
  --kino-dt 0.05 \
  --kino-model-calibration configs/spot_kino_calibration_yaw110.json \
  --kino-save-plan paths/empty_room_kino_rrt_step010_yaw110.json
```

```bash
python plot_kino_rrt_plan.py \
  --env envs/empty_room.json \
  --plan paths/empty_room_kino_rrt_step010_yaw110.json \
  --save figures/empty_room_kino_rrt_step010_yaw110.png
```

Teaching point: shorter primitives and simple calibration improve the analytic model, but this is still open-loop command replay.

---

## 6. MCTS / UCB Online Planning

This section compares rollout models and tuning knobs.

### 6.1 PPO-in-the-loop rollout model: slow but faithful

This shows candidate futures by stepping the learned Spot policy and Isaac physics. It is intentionally slow.

```bash
python -u ausros_planning_locomotion_demo.py \
  --robot spot \
  --mode waypoint \
  --planner mcts \
  --env envs/empty_room.json \
  --mcts-rollout-model ppo \
  --ppo-render-rollouts \
  --ppo-rollouts 4 \
  --ppo-horizon 3 \
  --ppo-command-duration 0.25 \
  --mcts-debug-every 1
```

Emergency shorter version if the visible PPO rollout is too slow:

```bash
python -u ausros_planning_locomotion_demo.py \
  --robot spot \
  --mode waypoint \
  --planner mcts \
  --env envs/empty_room.json \
  --mcts-rollout-model ppo \
  --ppo-render-rollouts \
  --ppo-rollouts 2 \
  --ppo-horizon 2 \
  --ppo-command-duration 0.25 \
  --mcts-debug-every 1
```

### 6.2 Kinematic rollout model: same planner idea, much faster

```bash
python -u ausros_planning_locomotion_demo.py \
  --robot spot \
  --mode waypoint \
  --planner mcts \
  --env envs/empty_room.json \
  --mcts-rollout-model kinematic \
  --mcts-render-rollouts \
  --mcts-max-rendered-rollouts 20 \
  --mcts-rollouts 32 \
  --mcts-horizon 6 \
  --mcts-command-duration 0.15 \
  --mcts-debug-every 1
```

### 6.3 More rollouts and longer horizon (re-run 2.3 for comparison)

```bash
python -u ausros_planning_locomotion_demo.py \
  --robot spot \
  --mode waypoint \
  --planner mcts \
  --env envs/default_room.json \
  --mcts-rollout-model kinematic \
  --mcts-rollouts 128 \
  --mcts-horizon 10 \
  --mcts-command-duration 0.15 \
  --mcts-debug-every 1 \
  --dynamic-obstacles
```

Teaching point: more rollouts and longer horizons improve search, but each replan becomes slower.

### 6.4 Reward knob: aggressive goal-seeking

```bash
python -u ausros_planning_locomotion_demo.py \
  --robot spot \
  --mode waypoint \
  --planner mcts \
  --env envs/default_room.json \
  --mcts-rollout-model kinematic \
  --mcts-rollouts 128 \
  --mcts-horizon 10 \
  --mcts-command-duration 0.15 \
  --mcts-goal-weight 10.0 \
  --mcts-clearance-weight 6.0 \
  --mcts-path-weight 0.0 \
  --mcts-debug-every 1 \
  --dynamic-obstacles
```

Expected effect: more direct motion toward the goal, possibly closer to obstacles.

### 6.5 Reward knob: cautious clearance-seeking

```bash
python -u ausros_planning_locomotion_demo.py \
  --robot spot \
  --mode waypoint \
  --planner mcts \
  --env envs/default_room.json \
  --mcts-rollout-model kinematic \
  --mcts-rollouts 128 \
  --mcts-horizon 10 \
  --mcts-command-duration 0.15 \
  --mcts-goal-weight 5.0 \
  --mcts-clearance-weight 18.0 \
  --mcts-path-weight 0.0 \
  --mcts-debug-every 1 \
  --dynamic-obstacles
```

Expected effect: more conservative obstacle clearance, possibly slower or more hesitant.

### 6.6 Reward knob: guided path-following

This uses the default-room RRT path generated in Section 2.2.

```bash
python -u ausros_planning_locomotion_demo.py \
  --robot spot \
  --mode waypoint \
  --planner mcts \
  --env envs/default_room.json \
  --mcts-rollout-model kinematic \
  --mcts-guide-path paths/default_room_rrt.json \
  --mcts-rollouts 128 \
  --mcts-horizon 10 \
  --mcts-command-duration 0.15 \
  --mcts-goal-weight 6.0 \
  --mcts-clearance-weight 10.0 \
  --mcts-path-weight 8.0 \
  --mcts-debug-every 1
```

Expected effect: the planner is biased toward the guide path, while still replanning online.

---

## 7. Summary of Main Tuning Knobs

| Knob | Effect |
| --- | --- |
| `--follower sparse` | Chases sparse waypoints directly |
| `--follower dense` | Tracks a densified path with lookahead |
| `--kino-step-duration` | Shorter values reduce open-loop primitive duration |
| `--kino-model-calibration` | Applies simple scaling to the analytic kino model |
| `--mcts-rollout-model ppo` | More faithful but much slower rollout model |
| `--mcts-rollout-model kinematic` | Approximate but fast rollout model |
| `--mcts-rollouts` | More command futures evaluated per replan |
| `--mcts-horizon` | Longer lookahead in command steps |
| `--mcts-goal-weight` | Higher values push more aggressively toward the goal |
| `--mcts-clearance-weight` | Higher values prefer more obstacle clearance |
| `--mcts-path-weight` | Higher values follow the guide path more strongly |

---

## 8. Cleanup Generated Files

Generated plans, logs, and figures are safe to delete and regenerate.

```bash
rm -f paths/*_execution.json
rm -f paths/*_kino_rrt_*.json
rm -f figures/*.png
```