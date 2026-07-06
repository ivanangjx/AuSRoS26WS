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

## 4. Spot kino_rrt_lite (unguided)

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

## 5. Spot kino_rrt_lite (guided)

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

## 6. Spot kino_rrt_policy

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

## 7. Plot latest kino-RRT plan

```bash
cd /home/u7160740/Projects/AusrosWS_isaac51
python plot_kino_rrt_plan.py \
  --env envs/narrow_passage.json \
  --plan paths/latest_kino_rrt_plan.json \
  --guide paths/narrow_passage_sparse_failure.json \
  --save figures/kino_rrt_plan.png
```

## 8. Spot env-only MCTS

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

## 9. Spot path-guided MCTS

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

## 10. Optional ANYmal and H1 kinodynamic commands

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
