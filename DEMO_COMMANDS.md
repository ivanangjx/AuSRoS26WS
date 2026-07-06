# AusROS Isaac 5.1 Demo Commands

## 0. Workshop concept map

| Step | Showcase | Environment / scene | Main lesson |
| --- | --- | --- | --- |
| 0 | Manual learned-policy keyboard control | Isaac Sim built-in policy or keyboard-control scene | High-level velocity commands flow into a learned locomotion policy. |
| 1 | Geometric RRT base success | `envs/default_room.json`, `paths/default_room_rrt.json` | RRT finds a simple geometric path and the robot can execute it in an easy setting. |
| 2 | Geometric RRT narrow-passage challenge | `envs/narrow_passage.json`, `paths/narrow_passage_sparse_failure.json` | The same geometric planning idea becomes harder when clearance matters. |
| 3 | Sparse follower on narrow passage | `envs/narrow_passage.json`, `paths/narrow_passage_sparse_failure.json` | Sparse waypoint execution can fail or cut corners. |
| 4 | Pure pursuit on narrow passage | `envs/narrow_passage.json`, `paths/narrow_passage_sparse_failure.json` | The same global path can execute better with improved local tracking. |
| 5 | Planned vs executed plot | `envs/narrow_passage.json` | Plot the gap between planned path and robot trajectory. |
| 6 | Multi-robot comparison | `envs/zigzag_corridor.json`, `paths/zigzag_corridor_rrt.json` | Executability depends on robot and learned locomotion policy. |
| 7 | `kino_rrt_lite` basic | `envs/default_room.json`, optional `paths/default_room_rrt.json` | Command-space planning is easier to explain in a simple environment. |
| 8 | `kino_rrt_lite` stress test | `envs/zigzag_corridor.json`, `paths/zigzag_corridor_rrt.json` | Repeated turns make command-space planning harder. |
| 9 | Kino planned vs executed plot | `default_room` or `zigzag_corridor` | Analytic command rollout can mismatch learned-policy execution. |
| 10 | MCTS / online replanning | `envs/default_room.json` first | Replanning from the observed robot state is more robust than trusting one long open-loop plan. |

## 1. Notes and assumptions

- Working directory: `/home/u7160740/Projects/AusrosWS_isaac51`
- Commands assume the Isaac Sim 5.1 environment is active.
- Isaac runtime commands should be run manually by the presenter.
- Generated execution logs and figures are demo outputs, not source artifacts.
- Main robot is Spot unless stated otherwise.
- Use explicit `--path-source file` when loading a saved path JSON.

## 2. Manual intro: Isaac Sim learned policy control

This should be the first live workshop demonstration.

1. Open Isaac Sim 5.1.
2. Run the built-in robot learned-policy or quadruped keyboard-control example if available.
3. Click the viewport so keyboard input is captured.
4. Use keyboard or manual controls to move Spot or the example robot.
5. Explain that the learned locomotion policy receives high-level commands such as `[vx, vy, yaw_rate]` and produces joint-level robot motion.

This step is for intuition only. It is not part of the logged planner comparisons.

### Optional script smoke tests

```bash
cd /home/u7160740/Projects/AusrosWS_isaac51
python -u ausros_planning_locomotion_demo.py \
  --robot spot \
  --mode smoke \
  --warmup-steps 120 \
  --max-steps 600
```

```bash
cd /home/u7160740/Projects/AusrosWS_isaac51
python -u ausros_planning_locomotion_demo.py \
  --robot anymal \
  --mode smoke \
  --warmup-steps 120 \
  --max-steps 600
```

```bash
cd /home/u7160740/Projects/AusrosWS_isaac51
python -u ausros_planning_locomotion_demo.py \
  --robot h1 \
  --mode smoke \
  --warmup-steps 200 \
  --max-steps 1000
```

## 3. Generate geometric RRT paths

Purpose: generate one easy baseline path, one sparse-failure path, and one turning-heavy zigzag path.

### A. Default room baseline

```bash
cd /home/u7160740/Projects/AusrosWS_isaac51
python rrt_2d_demo.py \
  --env envs/default_room.json \
  --seed 7 \
  --step-size 0.5 \
  --smooth-iters 100 \
  --inflation 0.60 \
  --save paths/default_room_rrt.json \
  --no-show
```

### B. Narrow passage stress path

```bash
cd /home/u7160740/Projects/AusrosWS_isaac51
python rrt_2d_demo.py \
  --env envs/narrow_passage.json \
  --seed 7 \
  --step-size 0.5 \
  --smooth-iters 100 \
  --inflation 0.25 \
  --save paths/narrow_passage_sparse_failure.json \
  --no-show
```

### C. Zigzag corridor comparison path

```bash
cd /home/u7160740/Projects/AusrosWS_isaac51
python rrt_2d_demo.py \
  --env envs/zigzag_corridor.json \
  --seed 4 \
  --step-size 0.35 \
  --smooth-iters 100 \
  --inflation 0.20 \
  --save paths/zigzag_corridor_rrt.json \
  --no-show
```

Lower `--smooth-iters` if the path becomes too straight. Increase `--smooth-iters` if the path is too jagged.

## 4. Geometric RRT baseline on default_room

Purpose: show the planner and follower stack working in a simple environment before moving to failure cases.

```bash
cd /home/u7160740/Projects/AusrosWS_isaac51
python -u ausros_planning_locomotion_demo.py \
  --robot spot \
  --mode waypoint \
  --planner rrt \
  --follower pure_pursuit \
  --env envs/default_room.json \
  --path-source file \
  --path-file paths/default_room_rrt.json \
  --warmup-steps 120 \
  --max-steps 3000 \
  --execution-log paths/default_room_spot_execution.json
```

Optional plot:

```bash
cd /home/u7160740/Projects/AusrosWS_isaac51
python plot_geometric_rrt_execution.py \
  --env envs/default_room.json \
  --path paths/default_room_rrt.json \
  --execution-log paths/default_room_spot_execution.json \
  --save figures/default_room_spot_execution.png
```

## 5. Geometric RRT + sparse follower on narrow_passage

Purpose: test whether a geometrically valid RRT path is executable under sparse waypoint chasing.

```bash
cd /home/u7160740/Projects/AusrosWS_isaac51
python -u ausros_planning_locomotion_demo.py \
  --robot spot \
  --mode waypoint \
  --planner rrt \
  --follower sparse \
  --env envs/narrow_passage.json \
  --path-source file \
  --path-file paths/narrow_passage_sparse_failure.json \
  --warmup-steps 120 \
  --max-steps 3000 \
  --execution-log paths/narrow_passage_sparse_execution.json
```

## 6. Geometric RRT + pure pursuit on narrow_passage

Purpose: pure pursuit uses a lookahead target along a densified path. It can improve execution without changing the global planner.

```bash
cd /home/u7160740/Projects/AusrosWS_isaac51
python -u ausros_planning_locomotion_demo.py \
  --robot spot \
  --mode waypoint \
  --planner rrt \
  --follower pure_pursuit \
  --env envs/narrow_passage.json \
  --path-source file \
  --path-file paths/narrow_passage_sparse_failure.json \
  --warmup-steps 120 \
  --max-steps 3000 \
  --execution-log paths/narrow_passage_pure_pursuit_execution.json
```

## 7. Planned vs executed plots for geometric RRT

The plot shows world bounds, obstacles, the planned RRT path, the dense path when available, the executed trajectory, and the start and goal.

### Default room plot

```bash
cd /home/u7160740/Projects/AusrosWS_isaac51
python plot_geometric_rrt_execution.py \
  --env envs/default_room.json \
  --path paths/default_room_rrt.json \
  --execution-log paths/default_room_spot_execution.json \
  --save figures/default_room_spot_execution.png
```

### Narrow passage sparse plot

```bash
cd /home/u7160740/Projects/AusrosWS_isaac51
python plot_geometric_rrt_execution.py \
  --env envs/narrow_passage.json \
  --path paths/narrow_passage_sparse_failure.json \
  --execution-log paths/narrow_passage_sparse_execution.json \
  --save figures/narrow_passage_sparse_execution.png
```

### Narrow passage pure-pursuit plot

```bash
cd /home/u7160740/Projects/AusrosWS_isaac51
python plot_geometric_rrt_execution.py \
  --env envs/narrow_passage.json \
  --path paths/narrow_passage_sparse_failure.json \
  --execution-log paths/narrow_passage_pure_pursuit_execution.json \
  --save figures/narrow_passage_pure_pursuit_execution.png
```

## 8. Multi-robot comparison on zigzag_corridor

Purpose: use the same global path and environment to show robot-dependent executability.

- H1 has no lateral velocity command freedom.
- ANYmal may struggle on sharp turns.
- Spot may be more forgiving.

### Spot pure pursuit

```bash
cd /home/u7160740/Projects/AusrosWS_isaac51
python -u ausros_planning_locomotion_demo.py \
  --robot spot \
  --mode waypoint \
  --planner rrt \
  --follower pure_pursuit \
  --env envs/zigzag_corridor.json \
  --path-source file \
  --path-file paths/zigzag_corridor_rrt.json \
  --warmup-steps 120 \
  --max-steps 3000 \
  --execution-log paths/zigzag_corridor_spot_pure_pursuit_execution.json
```

### H1 sparse

```bash
cd /home/u7160740/Projects/AusrosWS_isaac51
python -u ausros_planning_locomotion_demo.py \
  --robot h1 \
  --mode waypoint \
  --planner rrt \
  --follower sparse \
  --env envs/zigzag_corridor.json \
  --path-source file \
  --path-file paths/zigzag_corridor_rrt.json \
  --warmup-steps 200 \
  --max-steps 5000 \
  --execution-log paths/zigzag_corridor_h1_sparse_execution.json
```

### ANYmal sparse

```bash
cd /home/u7160740/Projects/AusrosWS_isaac51
python -u ausros_planning_locomotion_demo.py \
  --robot anymal \
  --mode waypoint \
  --planner rrt \
  --follower sparse \
  --env envs/zigzag_corridor.json \
  --path-source file \
  --path-file paths/zigzag_corridor_rrt.json \
  --warmup-steps 120 \
  --max-steps 3000 \
  --execution-log paths/zigzag_corridor_anymal_sparse_execution.json
```

### ANYmal pure pursuit

```bash
cd /home/u7160740/Projects/AusrosWS_isaac51
python -u ausros_planning_locomotion_demo.py \
  --robot anymal \
  --mode waypoint \
  --planner rrt \
  --follower pure_pursuit \
  --env envs/zigzag_corridor.json \
  --path-source file \
  --path-file paths/zigzag_corridor_rrt.json \
  --warmup-steps 120 \
  --max-steps 3000 \
  --execution-log paths/zigzag_corridor_anymal_pure_pursuit_execution.json
```

### Matching plot commands

```bash
cd /home/u7160740/Projects/AusrosWS_isaac51
python plot_geometric_rrt_execution.py \
  --env envs/zigzag_corridor.json \
  --path paths/zigzag_corridor_rrt.json \
  --execution-log paths/zigzag_corridor_spot_pure_pursuit_execution.json \
  --save figures/zigzag_corridor_spot_pure_pursuit_execution.png
```

```bash
cd /home/u7160740/Projects/AusrosWS_isaac51
python plot_geometric_rrt_execution.py \
  --env envs/zigzag_corridor.json \
  --path paths/zigzag_corridor_rrt.json \
  --execution-log paths/zigzag_corridor_h1_sparse_execution.json \
  --save figures/zigzag_corridor_h1_sparse_execution.png
```

```bash
cd /home/u7160740/Projects/AusrosWS_isaac51
python plot_geometric_rrt_execution.py \
  --env envs/zigzag_corridor.json \
  --path paths/zigzag_corridor_rrt.json \
  --execution-log paths/zigzag_corridor_anymal_sparse_execution.json \
  --save figures/zigzag_corridor_anymal_sparse_execution.png
```

```bash
cd /home/u7160740/Projects/AusrosWS_isaac51
python plot_geometric_rrt_execution.py \
  --env envs/zigzag_corridor.json \
  --path paths/zigzag_corridor_rrt.json \
  --execution-log paths/zigzag_corridor_anymal_pure_pursuit_execution.json \
  --save figures/zigzag_corridor_anymal_pure_pursuit_execution.png
```

## 9. Kinodynamic RRT-lite on default_room

Purpose: start with `default_room` to explain command-space planning without narrow-passage difficulty.

### Spot unguided

```bash
cd /home/u7160740/Projects/AusrosWS_isaac51
python -u ausros_planning_locomotion_demo.py \
  --robot spot \
  --mode waypoint \
  --planner kino_rrt_lite \
  --env envs/default_room.json \
  --warmup-steps 120 \
  --max-steps 3000
```

### Spot guided by geometric RRT

```bash
cd /home/u7160740/Projects/AusrosWS_isaac51
python -u ausros_planning_locomotion_demo.py \
  --robot spot \
  --mode waypoint \
  --planner kino_rrt_lite \
  --env envs/default_room.json \
  --kino-guide-path paths/default_room_rrt.json \
  --kino-guide-weight 4.0 \
  --kino-guide-sample-rate 0.35 \
  --warmup-steps 120 \
  --max-steps 3000
```

### Optional Spot `simple3` teaching mode

This is for teaching action-space planning only. It limits `kino_rrt_lite` to forward, turn-left, and turn-right primitives, so it may perform worse in harder environments.

```bash
cd /home/u7160740/Projects/AusrosWS_isaac51
python -u ausros_planning_locomotion_demo.py \
  --robot spot \
  --mode waypoint \
  --planner kino_rrt_lite \
  --env envs/default_room.json \
  --kino-action-set simple3 \
  --kino-action-samples 0 \
  --warmup-steps 120 \
  --max-steps 3000
```

### Optional: calibrate the lite rollout model

Calibration is optional. It fits a simple scale correction from observed execution, may improve prediction, does not guarantee collision-free execution, and may overfit to one robot, environment, or run.

```bash
cd /home/u7160740/Projects/AusrosWS_isaac51
python fit_kino_calibration.py \
  --plan paths/latest_kino_rrt_plan.json \
  --robot spot \
  --save configs/spot_kino_calibration.json
```

Then rerun `kino_rrt_lite` with the optional calibration file:

```bash
cd /home/u7160740/Projects/AusrosWS_isaac51
python -u ausros_planning_locomotion_demo.py \
  --robot spot \
  --mode waypoint \
  --planner kino_rrt_lite \
  --env envs/default_room.json \
  --kino-model-calibration configs/spot_kino_calibration.json \
  --warmup-steps 120 \
  --max-steps 3000
```

## 10. Kinodynamic RRT-lite stress on zigzag_corridor

Purpose: the zigzag corridor stresses repeated turns and makes command-space search harder.

```bash
cd /home/u7160740/Projects/AusrosWS_isaac51
python -u ausros_planning_locomotion_demo.py \
  --robot spot \
  --mode waypoint \
  --planner kino_rrt_lite \
  --env envs/zigzag_corridor.json \
  --kino-guide-path paths/zigzag_corridor_rrt.json \
  --kino-guide-weight 4.0 \
  --kino-guide-sample-rate 0.35 \
  --warmup-steps 120 \
  --max-steps 3000
```

## 11. Plot kino-RRT planned vs executed

Purpose: compare the analytic command rollout planned by `kino_rrt_lite` against the actual trajectory executed by the learned locomotion policy. If the planned path looks safe but the executed trajectory collides, the issue is model mismatch.

```bash
cd /home/u7160740/Projects/AusrosWS_isaac51
python plot_kino_rrt_plan.py \
  --env envs/zigzag_corridor.json \
  --plan paths/latest_kino_rrt_plan.json \
  --guide paths/zigzag_corridor_rrt.json \
  --save figures/kino_rrt_plan.png
```

The same plotter can be used with `default_room` or `narrow_passage` if the latest kino plan came from that environment.

## 12. Policy-aware kino-RRT optional

This is optional and advanced. It is not full physics-level kinodynamic RRT. It adds conservative policy-aware command penalties on top of the lightweight command-space planner.

```bash
cd /home/u7160740/Projects/AusrosWS_isaac51
python -u ausros_planning_locomotion_demo.py \
  --robot spot \
  --mode waypoint \
  --planner kino_rrt_policy \
  --env envs/default_room.json \
  --warmup-steps 120 \
  --max-steps 3000
```

## 13. MCTS / online replanning on default_room

Purpose: MCTS replans online from the current observed robot state instead of trusting one long open-loop command plan. It may still use a simplified rollout model, but repeated replanning makes it more robust to execution deviation.

### Env-only MCTS

```bash
cd /home/u7160740/Projects/AusrosWS_isaac51
python -u ausros_planning_locomotion_demo.py \
  --robot spot \
  --mode waypoint \
  --planner mcts \
  --mcts-rollout-model kinematic \
  --env envs/default_room.json \
  --warmup-steps 120 \
  --max-steps 3000
```

### Path-guided MCTS

```bash
cd /home/u7160740/Projects/AusrosWS_isaac51
python -u ausros_planning_locomotion_demo.py \
  --robot spot \
  --mode waypoint \
  --planner mcts \
  --mcts-rollout-model kinematic \
  --env envs/default_room.json \
  --mcts-guide-path paths/default_room_rrt.json \
  --warmup-steps 120 \
  --max-steps 3000
```

To show a changed obstacle layout without live dynamic obstacle tracking, copy or edit an environment JSON and rerun. Do not claim live dynamic obstacle avoidance unless runtime obstacle updates are wired into the planner.

## 14. Optional MCTS stress on narrow_passage

```bash
cd /home/u7160740/Projects/AusrosWS_isaac51
python -u ausros_planning_locomotion_demo.py \
  --robot spot \
  --mode waypoint \
  --planner mcts \
  --mcts-rollout-model kinematic \
  --env envs/narrow_passage.json \
  --mcts-guide-path paths/narrow_passage_sparse_failure.json \
  --warmup-steps 120 \
  --max-steps 3000
```

## 15. Suggested live workshop order

1. Manual Isaac Sim learned-policy keyboard control
2. Generate or show `default_room` geometric RRT path
3. Execute `default_room` RRT path successfully
4. Generate or show `narrow_passage` RRT path
5. Sparse follower on `narrow_passage`
6. Pure pursuit on the same `narrow_passage` path
7. Plot sparse vs pure-pursuit execution
8. Multi-robot zigzag comparison
9. `kino_rrt_lite` on `default_room`
10. Guided `kino_rrt_lite` on `default_room`
11. Guided `kino_rrt_lite` stress on `zigzag_corridor`
12. Plot kino planned vs executed
13. MCTS on `default_room`
14. Optional MCTS modified-obstacle-layout rerun
15. Discussion and Q&A

## 16. Teaching notes / likely questions

- Why show `default_room` before `narrow_passage`? It establishes that the planner and follower stack works in a simple setting before showing the limits.
- Why start `kino_rrt_lite` in `default_room`? It isolates the idea of command-space planning before adding narrow passages or repeated turns.
- Why then show `zigzag_corridor`? It stresses turning and makes command-space search and robot tracking limits visible.
- Can MCTS handle moving obstacles? Only if the planner receives updated obstacle states. In this demo, use modified layouts and reruns unless dynamic obstacle updates are implemented.
- Why does environment choice matter? `default_room` explains mechanics, `narrow_passage` stresses clearance and tracking, and `zigzag_corridor` stresses turning and robot-dependent executability.
- Why can sparse look closer to the path than pure pursuit? Sparse directly chases waypoints and may visually follow straight chords, but can still cut corners or be less robust. Pure pursuit tracks a lookahead target and may round corners.
- Why can `kino_rrt_lite` be worse than geometric RRT? It solves a harder search problem in pose and command space and depends on an approximate rollout model.
- Why does `kino_rrt_lite` collide if it plans commands? The analytic SE(2) rollout model can differ from the learned locomotion policy execution.
- Why does MCTS help? It replans online from the observed robot state instead of trusting one long open-loop plan.
