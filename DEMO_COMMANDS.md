# Workshop Commands

## 1. Generate narrow-passage geometric RRT path

```bash
cd /home/u7160740/Projects/AusrosWS_isaac51
python -u rrt_2d_demo.py \
  --env envs/narrow_passage.json \
  --save paths/narrow_passage_rrt_path.json \
  --no-show
```

## 2. Spot sparse follower

```bash
cd /home/u7160740/Projects/AusrosWS_isaac51
python -u ausros_planning_locomotion_demo.py \
  --robot spot \
  --mode waypoint \
  --planner rrt \
  --follower sparse \
  --env envs/narrow_passage.json \
  --path-file paths/narrow_passage_rrt_path.json \
  --warmup-steps 120 \
  --max-steps 3000
```

## 3. Spot pure pursuit

```bash
cd /home/u7160740/Projects/AusrosWS_isaac51
python -u ausros_planning_locomotion_demo.py \
  --robot spot \
  --mode waypoint \
  --planner rrt \
  --follower pure_pursuit \
  --env envs/narrow_passage.json \
  --path-file paths/narrow_passage_rrt_path.json \
  --warmup-steps 120 \
  --max-steps 3000
```

## 4. Spot sparse follower with execution log

```bash
cd /home/u7160740/Projects/AusrosWS_isaac51
python -u ausros_planning_locomotion_demo.py \
  --robot spot \
  --mode waypoint \
  --planner rrt \
  --path-source file \
  --path-file paths/narrow_passage_sparse_failure.json \
  --follower sparse \
  --warmup-steps 120 \
  --max-steps 3000 \
  --execution-log paths/latest_rrt_sparse_execution.json
```

## 5. Plot sparse execution

```bash
cd /home/u7160740/Projects/AusrosWS_isaac51
python plot_geometric_rrt_execution.py \
  --env envs/narrow_passage.json \
  --path paths/narrow_passage_sparse_failure.json \
  --execution-log paths/latest_rrt_sparse_execution.json \
  --save figures/rrt_sparse_execution.png
```

## 6. Spot pure pursuit with execution log

```bash
cd /home/u7160740/Projects/AusrosWS_isaac51
python -u ausros_planning_locomotion_demo.py \
  --robot spot \
  --mode waypoint \
  --planner rrt \
  --path-source file \
  --path-file paths/narrow_passage_sparse_failure.json \
  --follower pure_pursuit \
  --warmup-steps 120 \
  --max-steps 3000 \
  --execution-log paths/latest_rrt_pure_pursuit_execution.json
```

## 7. Plot pure pursuit execution

```bash
cd /home/u7160740/Projects/AusrosWS_isaac51
python plot_geometric_rrt_execution.py \
  --env envs/narrow_passage.json \
  --path paths/narrow_passage_sparse_failure.json \
  --execution-log paths/latest_rrt_pure_pursuit_execution.json \
  --save figures/rrt_pure_pursuit_execution.png
```

## 8. Spot kino_rrt_lite (unguided)

Unguided `kino_rrt_lite` may struggle in narrow passages.

```bash
cd /home/u7160740/Projects/AusrosWS_isaac51
python -u ausros_planning_locomotion_demo.py \
  --robot spot \
  --mode waypoint \
  --planner kino_rrt_lite \
  --env envs/narrow_passage.json \
  --warmup-steps 120 \
  --max-steps 3000
```

## 9. Spot kino_rrt_lite (guided)

Guided `kino_rrt_lite` uses the geometric RRT path as a soft corridor hint, while still planning velocity commands.

```bash
cd /home/u7160740/Projects/AusrosWS_isaac51
python -u ausros_planning_locomotion_demo.py \
  --robot spot \
  --mode waypoint \
  --planner kino_rrt_lite \
  --env envs/narrow_passage.json \
  --kino-guide-path paths/narrow_passage_sparse_failure.json \
  --kino-guide-weight 4.0 \
  --kino-guide-sample-rate 0.35 \
  --warmup-steps 120 \
  --max-steps 3000
```

## 10. Spot kino_rrt_policy

```bash
cd /home/u7160740/Projects/AusrosWS_isaac51
python -u ausros_planning_locomotion_demo.py \
  --robot spot \
  --mode waypoint \
  --planner kino_rrt_policy \
  --env envs/narrow_passage.json \
  --warmup-steps 120 \
  --max-steps 3000
```

## 11. Plot latest kino-RRT plan

```bash
cd /home/u7160740/Projects/AusrosWS_isaac51
python plot_kino_rrt_plan.py \
  --env envs/narrow_passage.json \
  --plan paths/latest_kino_rrt_plan.json \
  --guide paths/narrow_passage_sparse_failure.json \
  --save figures/kino_rrt_plan.png
```

## 12. Spot env-only MCTS

```bash
cd /home/u7160740/Projects/AusrosWS_isaac51
python -u ausros_planning_locomotion_demo.py \
  --robot spot \
  --mode waypoint \
  --planner mcts \
  --mcts-rollout-model kinematic \
  --env envs/narrow_passage.json \
  --warmup-steps 120 \
  --max-steps 3000
```

## 13. Spot path-guided MCTS

```bash
cd /home/u7160740/Projects/AusrosWS_isaac51
python -u ausros_planning_locomotion_demo.py \
  --robot spot \
  --mode waypoint \
  --planner mcts \
  --mcts-rollout-model kinematic \
  --env envs/narrow_passage.json \
  --mcts-guide-path paths/narrow_passage_rrt_path.json \
  --warmup-steps 120 \
  --max-steps 3000
```

## 14. Optional ANYmal and H1 kinodynamic commands

```bash
cd /home/u7160740/Projects/AusrosWS_isaac51
python -u ausros_planning_locomotion_demo.py \
  --robot anymal \
  --mode waypoint \
  --planner kino_rrt_lite \
  --env envs/narrow_passage.json \
  --warmup-steps 120 \
  --max-steps 3000
```

```bash
cd /home/u7160740/Projects/AusrosWS_isaac51
python -u ausros_planning_locomotion_demo.py \
  --robot anymal \
  --mode waypoint \
  --planner kino_rrt_policy \
  --env envs/narrow_passage.json \
  --warmup-steps 120 \
  --max-steps 3000
```

```bash
cd /home/u7160740/Projects/AusrosWS_isaac51
python -u ausros_planning_locomotion_demo.py \
  --robot h1 \
  --mode waypoint \
  --planner kino_rrt_lite \
  --env envs/narrow_passage.json \
  --warmup-steps 200 \
  --max-steps 5000 \
  --kino-max-iters 6000 \
  --kino-step-duration 0.5 \
  --kino-dt 0.1 \
  --kino-goal-radius 0.6
```

```bash
cd /home/u7160740/Projects/AusrosWS_isaac51
python -u ausros_planning_locomotion_demo.py \
  --robot h1 \
  --mode waypoint \
  --planner kino_rrt_policy \
  --env envs/narrow_passage.json \
  --warmup-steps 200 \
  --max-steps 5000 \
  --kino-max-iters 6000 \
  --kino-step-duration 0.5 \
  --kino-dt 0.1 \
  --kino-goal-radius 0.6
```

## Zigzag corridor demo

### 1. Generate zigzag geometric RRT path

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

If the path is too jagged, increase `--smooth-iters`. If smoothing removes too much zigzag, decrease `--smooth-iters`.

### 2. Run Spot sparse follower on it

```bash
cd /home/u7160740/Projects/AusrosWS_isaac51
python -u ausros_planning_locomotion_demo.py \
  --robot spot \
  --mode waypoint \
  --planner rrt \
  --follower sparse \
  --env envs/zigzag_corridor.json \
  --path-file paths/zigzag_corridor_rrt.json \
  --warmup-steps 120 \
  --max-steps 3000 \
  --execution-log paths/zigzag_corridor_sparse_execution.json
```

### 3. Run Spot pure pursuit on it

```bash
cd /home/u7160740/Projects/AusrosWS_isaac51
python -u ausros_planning_locomotion_demo.py \
  --robot spot \
  --mode waypoint \
  --planner rrt \
  --follower pure_pursuit \
  --env envs/zigzag_corridor.json \
  --path-file paths/zigzag_corridor_rrt.json \
  --warmup-steps 120 \
  --max-steps 3000 \
  --execution-log paths/zigzag_corridor_pure_pursuit_execution.json
```

### 4. Plot sparse execution

```bash
cd /home/u7160740/Projects/AusrosWS_isaac51
python plot_geometric_rrt_execution.py \
  --env envs/zigzag_corridor.json \
  --path paths/zigzag_corridor_rrt.json \
  --execution-log paths/zigzag_corridor_sparse_execution.json \
  --save figures/zigzag_corridor_sparse_execution.png
```

### 5. Plot pure pursuit execution

```bash
cd /home/u7160740/Projects/AusrosWS_isaac51
python plot_geometric_rrt_execution.py \
  --env envs/zigzag_corridor.json \
  --path paths/zigzag_corridor_rrt.json \
  --execution-log paths/zigzag_corridor_pure_pursuit_execution.json \
  --save figures/zigzag_corridor_pure_pursuit_execution.png
```
