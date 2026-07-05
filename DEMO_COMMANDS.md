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

## 4. Spot kino_rrt_lite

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

## 5. Spot kino_rrt_policy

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

## 6. Spot env-only MCTS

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

## 7. Spot path-guided MCTS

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

## 8. Optional ANYmal and H1 kinodynamic commands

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
