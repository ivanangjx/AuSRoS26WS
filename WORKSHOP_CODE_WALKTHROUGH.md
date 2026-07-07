# Workshop Code Walkthrough

Primary codebase used for these notes: `/home/u7160740/Projects/AusrosWS_isaac51`

Secondary cross-reference used only where needed: `/home/u7160740/Projects/AusrosWS`

Line numbers below were verified with `nl -ba`. Paths are relative to `AusrosWS_isaac51` unless a `../AusrosWS/...` path is shown.

## A. Demo Entry Point And CLI Flags

- `Workshop section title:` Demo entry point, wrapper script, and the flags participants will actually touch.
- `What to explain:` `rrt_policy_waypoint_poc.py` is only a wrapper. The real CLI lives in `ausros_planning_locomotion_demo.py`. This is where robot choice, planner choice, follower choice, obstacle inflation, rollout visibility, and MCTS/PPO settings are defined.
- `Relevant files:` `rrt_policy_waypoint_poc.py`, `ausros_planning_locomotion_demo.py`, `robot_policy_factory.py`.
- `Exact line ranges:` `rrt_policy_waypoint_poc.py:1-9`, `ausros_planning_locomotion_demo.py:190-434`, `ausros_planning_locomotion_demo.py:583-696`, `robot_policy_factory.py:11-16`.
- `Short excerpt:`

```python
from ausros_planning_locomotion_demo import main

if __name__ == "__main__":
    raise SystemExit(main())
```

```python
parser.add_argument("--planner", choices=ALL_PLANNER_CHOICES, default="rrt")
parser.add_argument("--mcts-rollout-model", choices=("kinematic", "ppo"), default="kinematic")
parser.add_argument("--mcts-render-rollouts", action="store_true")
parser.add_argument("--ppo-render-rollouts", action="store_true")
```

- `What to point out:` `--robot` currently exposes only `spot`, `anymal`, and `h1` in this Isaac 5.1 branch. `--follower dense` is a participant-facing alias that gets remapped to `pure_pursuit`. `--planner kino_rrt` is also remapped to `kino_rrt_lite`.
- `Suggested live demo command:` `python rrt_policy_waypoint_poc.py --robot spot --mode waypoint --planner rrt --follower pure_pursuit --warmup-steps 200`
- `Expected participant observation:` The startup printout echoes the chosen robot, planner, follower, limits, warmup, and rollout settings before Isaac Sim is initialized.
- `Common question or warning:` The pending `--robot go2` workshop commands do not match the current Isaac 5.1 branch. `robot_policy_factory.py:11-16` explicitly says Go2 is unavailable here.

Workshop-relevant flags found in the current CLI:

- `--robot`: `ausros_planning_locomotion_demo.py:193-195`
- `--mode`: `ausros_planning_locomotion_demo.py:198-203`
- `--planner`: `ausros_planning_locomotion_demo.py:256-260`
- `--follower`: `ausros_planning_locomotion_demo.py:222-227`
- `--warmup-steps`: `ausros_planning_locomotion_demo.py:240-245`
- `--lookahead-distance`: `ausros_planning_locomotion_demo.py:228-233`
- `--dense-spacing`: `ausros_planning_locomotion_demo.py:234-239`
- `--max-vx`, `--max-vy`, `--max-yaw-rate`: `ausros_planning_locomotion_demo.py:253-255`
- `--kino-obstacle-inflation`: `ausros_planning_locomotion_demo.py:285-290`
- `--kino-robot-radius`: `ausros_planning_locomotion_demo.py:291-296`
- `--mcts-obstacle-inflation`: `ausros_planning_locomotion_demo.py:373-378`
- `--mcts-rollout-model`: `ausros_planning_locomotion_demo.py:353-358`
- `--mcts-render-rollouts`: `ausros_planning_locomotion_demo.py:409-418`
- `--ppo-render-rollouts`: `ausros_planning_locomotion_demo.py:428-431`
- `--mcts-rollouts`, `--mcts-horizon`, `--mcts-dt`: `ausros_planning_locomotion_demo.py:363-365`
- `--ppo-rollouts`, `--ppo-horizon`, `--ppo-command-duration`: `ausros_planning_locomotion_demo.py:420-426`
- `--mcts-goal-weight`, `--mcts-clearance-weight`, `--mcts-path-weight`: `ausros_planning_locomotion_demo.py:379-395`
- `--enable-replanning`, `--replan-threshold`, `--replan-cooldown`, `--max-replans`: `ausros_planning_locomotion_demo.py:359-362`

## B. Robot Selection And Policy Loading

- `Workshop section title:` Which robot policy is loaded, and how robot-specific motion limits enter the demo.
- `What to explain:` The robot factory decides spawn height, policy class, motion limits, and whether lateral velocity is supported. The main controller then uses those limits to clamp every command before the learned policy sees it.
- `Relevant files:` `robot_policy_factory.py`, `ausros_planning_locomotion_demo.py`, `../AusrosWS/robot_policy_factory.py`.
- `Exact line ranges:` `robot_policy_factory.py:11-16`, `robot_policy_factory.py:48-75`, `robot_policy_factory.py:78-112`, `ausros_planning_locomotion_demo.py:625-632`, `ausros_planning_locomotion_demo.py:1343-1355`, `ausros_planning_locomotion_demo.py:1376-1396`, `ausros_planning_locomotion_demo.py:2175-2187`, `../AusrosWS/robot_policy_factory.py:43-59`, `../AusrosWS/robot_policy_factory.py:79-110`.
- `Short excerpt:`

```python
if robot_name == "h1":
    return RobotDefaults(
        robot_name="h1",
        ...
        default_motion_limits=MotionLimits(max_vx=0.35, max_vy=0.0, max_yaw_rate=0.35),
        supports_lateral_velocity=False,
    )
```

```python
if self.supports_lateral_velocity:
    vy = clamp(vy, -self.max_vy, self.max_vy)
else:
    vy = 0.0
```

- `What to point out:` `SpotFlatTerrainPolicy`, `AnymalFlatTerrainPolicy`, and `H1FlatTerrainPolicy` are active in this branch. `Go2FlatTerrainPolicy` is `NOT FOUND` in the active Isaac 5.1 branch and is only present in the sibling `AusrosWS` repo.
- `Suggested live demo command:` `python rrt_policy_waypoint_poc.py --robot anymal --mode smoke --max-steps 600`
- `Expected participant observation:` Startup prints different motion limits and different spawn heights per robot. H1 is configured as non-holonomic at the command level because `max_vy=0.0`.
- `Common question or warning:` “Why does H1 ignore sideways motion?” Because lateral velocity is disabled twice: first in defaults (`robot_policy_factory.py:67-74`), then again at runtime by `_sanitize_command` (`ausros_planning_locomotion_demo.py:1343-1350`).

Robot policy classes found:

- `SpotFlatTerrainPolicy:` `robot_policy_factory.py:83-86`
- `AnymalFlatTerrainPolicy:` `robot_policy_factory.py:87-90`
- `H1FlatTerrainPolicy:` `robot_policy_factory.py:91-94`
- `Go2FlatTerrainPolicy:` `NOT FOUND` in `AusrosWS_isaac51`; present in `../AusrosWS/robot_policy_factory.py:81-95`

Post-warmup planning start pose:

- Recorded by `_record_planning_start_pose`: `ausros_planning_locomotion_demo.py:1376-1396`
- Triggered when warmup completes: `ausros_planning_locomotion_demo.py:2182-2185`

## C. Low-Level Velocity Command Interface

- `Workshop section title:` The planner controls the command interface, not the legs.
- `What to explain:` Everything funnels into the same 3-number interface: `[v_x, v_y, yaw_rate]`. Followers, MCTS, and kinodynamic plans all produce high-level velocity commands. The learned locomotion policy then turns those into joint-level motion.
- `Relevant files:` `ausros_planning_locomotion_demo.py`, `followers/sparse.py`, `followers/pure_pursuit.py`, `mcts_command_planner.py`, `kinodynamic_rrt_planner.py`.
- `Exact line ranges:` `ausros_planning_locomotion_demo.py:1336-1356`, `ausros_planning_locomotion_demo.py:1373-1374`, `ausros_planning_locomotion_demo.py:2246-2248`, `ausros_planning_locomotion_demo.py:2297-2299`, `ausros_planning_locomotion_demo.py:2362-2366`, `followers/sparse.py:95-118`, `followers/pure_pursuit.py:96-124`, `mcts_command_planner.py:27-35`, `kinodynamic_rrt_planner.py:127-186`.
- `Short excerpt:`

```python
self.command[:] = torch.tensor([vx, vy, yaw_rate], dtype=torch.float32, device=self.command.device)
...
self.policy.forward(dt, self.command)
```

- `What to point out:` The interface is 3D, but the geometric followers currently always set `v_y = 0.0`, and the default MCTS action set also has `v_y = 0.0`. In the current codebase, kinodynamic RRT is the only planner that can exploit nonzero lateral velocity on robots that support it.
- `Suggested live demo command:` `python rrt_policy_waypoint_poc.py --robot spot --mode waypoint --planner mcts --mcts-rollout-model kinematic --warmup-steps 200`
- `Expected participant observation:` Logs show commands like `cmd=(vx, vy, yaw_rate)` and those numbers change while the learned policy remains the same.
- `Common question or warning:` Keyboard/manual control sharing this same interface is `UNCLEAR` in code. The manual intro is documented in `DEMO_COMMANDS.md`, but a keyboard-control implementation is `NOT FOUND` in this repo.

## D. Planning Scene, Obstacles, And No-Go Regions

- `Workshop section title:` Red blocks are visualized no-go regions, and most failures are geometric/clearance failures.
- `What to explain:` Obstacles come from environment JSON files. The scene builder turns them into red visual boxes. The planners treat inflated rectangles and world bounds as no-go regions. That is different from waiting for a physical contact event.
- `Relevant files:` `envs/default_room.json`, `envs/narrow_passage.json`, `utils/path_io.py`, `ausros_planning_locomotion_demo.py`, `rrt_planner.py`, `kinodynamic_rrt_planner.py`, `mcts_command_planner.py`, `ppo_rollout_planner.py`.
- `Exact line ranges:` `envs/default_room.json:1-12`, `envs/narrow_passage.json:1-12`, `utils/path_io.py:150-165`, `utils/path_io.py:229-259`, `ausros_planning_locomotion_demo.py:150-151`, `ausros_planning_locomotion_demo.py:1041-1063`, `rrt_planner.py:50-56`, `rrt_planner.py:95-121`, `kinodynamic_rrt_planner.py:424-496`, `mcts_command_planner.py:139-239`, `ppo_rollout_planner.py:235-293`.
- `Short excerpt:`

```python
self._create_visual_box(
    stage,
    self.obstacle_runtime_specs[index].prim_path,
    center_xyz=(obstacle.center[0], obstacle.center[1], WORKSHOP_VISUAL_OBSTACLE_HEIGHT_M * 0.5),
    size_xyz=(obstacle.size[0], obstacle.size[1], WORKSHOP_VISUAL_OBSTACLE_HEIGHT_M),
    color_rgb=WORKSHOP_OBSTACLE_COLOR,
)
```

- `What to point out:` `WORKSHOP_OBSTACLE_COLOR` is red, but collision checking is geometric. There is no contact sensor or PhysX-contact-based failure check in the planning logic. `NOT FOUND`: explicit contact-event logic in the main planning/following code.
- `Suggested live demo command:` `python rrt_policy_waypoint_poc.py --robot spot --mode waypoint --planner rrt --follower sparse --env envs/narrow_passage.json --path-file paths/narrow_passage_sparse_failure.json --warmup-steps 200`
- `Expected participant observation:` The robot can “fail” even without a dramatic contact event because the executed motion leaves the intended clearance envelope.
- `Common question or warning:` In `narrow_passage.json`, the physical gap is inferred to be about `0.65 m` before inflation, from the obstacle centers/sizes in `envs/narrow_passage.json:8-10`. With `obstacle_inflation=0.25`, the effective free gap is only about `0.15 m`.

## E. Geometric RRT

- `Workshop section title:` RRT answers: can I draw a collision-free path from start to goal?
- `What to explain:` The geometric RRT uses point samples, nearest-node search, straight-line steering, straight-line collision checks, and path extraction plus shortcut smoothing.
- `Relevant files:` `rrt_planner.py`, `rrt_2d_demo.py`.
- `Exact line ranges:` `rrt_planner.py:67-196`, `rrt_2d_demo.py:20-38`, `rrt_2d_demo.py:175-221`.
- `Short excerpt:`

```python
sample = self._sample_free(goal)
nearest_index = self._nearest_index(nodes, sample)
new_point = self._steer(nodes[nearest_index], sample)
...
if math.dist(new_point, goal) <= self.goal_radius and self.is_edge_collision_free(new_point, goal):
```

- `What to point out:` This planner knows nothing about legged execution. Its edge is just a straight line in `(x, y)`. That is exactly why the workshop can show a valid path that still executes badly.
- `Suggested live demo command:` `python rrt_2d_demo.py --env envs/narrow_passage.json --inflation 0.0 --save paths/narrow_passage_infl0.json`
- `Expected participant observation:` With `--inflation 0.0`, RRT can often find a path that threads through gaps a point robot could use but a real robot-plus-controller cannot.
- `Common question or warning:` For the point-robot trap demo, set inflation to zero either with `rrt_2d_demo.py --inflation 0.0` (`rrt_2d_demo.py:28-33`, `rrt_2d_demo.py:183-193`) or by editing `envs/<scene>.json` `obstacle_inflation`.

## F. Sparse Waypoint Follower

- `Workshop section title:` A path is not a controller.
- `What to explain:` The sparse follower chases only the next waypoint. It computes target heading from the current robot pose to that waypoint, converts heading error into yaw-rate, scales forward speed by distance and heading, and smooths the command.
- `Relevant files:` `followers/sparse.py`, `ausros_planning_locomotion_demo.py`.
- `Exact line ranges:` `followers/sparse.py:50-131`, `ausros_planning_locomotion_demo.py:1398-1415`, `ausros_planning_locomotion_demo.py:2337-2366`.
- `Short excerpt:`

```python
target_yaw = math.atan2(dy_world, dx_world)
yaw_error = wrap_to_pi(target_yaw - robot_yaw)
yaw_rate = clamp(config.kp_yaw * yaw_error, -max_yaw_rate, max_yaw_rate)
desired_command = (forward_speed * goal_scale * ramp, 0.0, yaw_rate)
```

- `What to point out:` This controller never reasons about the rest of the path, only the current waypoint and the remaining sparse polyline for a debug deviation metric.
- `Suggested live demo command:` `python rrt_policy_waypoint_poc.py --robot spot --mode waypoint --planner rrt --follower sparse --env envs/narrow_passage.json --path-file paths/narrow_passage_sparse_failure.json --warmup-steps 200`
- `Expected participant observation:` The robot may cut corners, oscillate, or drift into the obstacle clearance margin even though the global path itself is valid.
- `Common question or warning:` `v_y` is `0.0` here by design. The sparse follower only produces forward speed plus yaw-rate in the current implementation.

## G. Pure Pursuit Follower

- `Workshop section title:` Pure pursuit improves the path-to-command interface.
- `What to explain:` The demo resamples the sparse RRT path into a denser tracking path, then uses a lookahead point farther along that dense path to generate a smoother command.
- `Relevant files:` `utils/geometry.py`, `followers/pure_pursuit.py`, `ausros_planning_locomotion_demo.py`.
- `Exact line ranges:` `utils/geometry.py:27-46`, `utils/geometry.py:83-107`, `followers/pure_pursuit.py:46-138`, `ausros_planning_locomotion_demo.py:1284-1295`, `ausros_planning_locomotion_demo.py:1417-1434`, `ausros_planning_locomotion_demo.py:2311-2366`.
- `Short excerpt:`

```python
next_lookahead_index = lookahead_index(
    dense_waypoints,
    start_index=next_path_index,
    lookahead_distance_m=config.lookahead_distance_m,
)
lookahead_xy = dense_waypoints[next_lookahead_index]
```

- `What to point out:` The improvement is not in the global planner. The improvement is in the local path-to-command conversion layer.
- `Suggested live demo command:` `python rrt_policy_waypoint_poc.py --robot spot --mode waypoint --planner rrt --follower pure_pursuit --env envs/narrow_passage.json --path-file paths/narrow_passage_sparse_failure.json --lookahead-distance 0.85 --warmup-steps 200`
- `Expected participant observation:` The robot tracks more smoothly, usually with less corner cutting and less oscillation than the sparse baseline.
- `Common question or warning:` If lookahead is too small, tracking becomes twitchy. If it is too large, the robot cuts corners again because it aims too far ahead.

## H. RRT Path To Velocity Command Mapping

- `Workshop section title:` How `(x, y)` path points become `[v_x, v_y, yaw_rate]`.
- `What to explain:` The current code does not convert path points into foot placements or joint targets. It turns path geometry into a heading target, then into a yaw-rate plus forward speed command.
- `Relevant files:` `followers/sparse.py`, `followers/pure_pursuit.py`, `ausros_planning_locomotion_demo.py`.
- `Exact line ranges:` `followers/sparse.py:94-118`, `followers/pure_pursuit.py:96-124`, `ausros_planning_locomotion_demo.py:1352-1356`, `ausros_planning_locomotion_demo.py:2362-2366`.
- `Short excerpt:`

```python
dx_world = lookahead_xy[0] - robot_x
dy_world = lookahead_xy[1] - robot_y
target_yaw = math.atan2(dy_world, dx_world)
yaw_error = wrap_to_pi(target_yaw - robot_yaw)
yaw_rate = clamp(config.kp_yaw * yaw_error, -max_yaw_rate, max_yaw_rate)
forward_speed = clamp(0.75 * lookahead_distance, 0.0, max_vx)
```

- `What to point out:` The current followers use world-frame target geometry, not body-frame cross-track control. `NOT FOUND`: explicit body-frame `x_body, y_body` error in the sparse and pure-pursuit followers.
- `Suggested live demo command:` `python rrt_policy_waypoint_poc.py --robot spot --mode waypoint --planner rrt --follower pure_pursuit --lookahead-distance 0.60 --warmup-steps 200`
- `Expected participant observation:` Changing the lookahead distance changes the command interface behavior immediately, even though the learned policy stays untouched.
- `Common question or warning:` In the current geometric followers, `v_y` is always zero. So the mapping is effectively “path target -> heading error -> forward speed plus yaw-rate.”

Pseudo-equations directly reflected by the code:

- Sparse follower:
  `target_yaw = atan2(y_target - y_robot, x_target - x_robot)`
  `yaw_error = wrap_to_pi(target_yaw - yaw_robot)`
  `yaw_rate = clamp(kp_yaw * yaw_error, -max_yaw_rate, max_yaw_rate)`
  `forward_speed = clamp(0.70 * target_distance, 0.0, max_vx)`
  `command = smooth_command(last_command, (forward_speed * goal_scale * ramp, 0.0, yaw_rate))`
- Pure pursuit follower:
  `target_yaw = atan2(y_lookahead - y_robot, x_lookahead - x_robot)`
  `yaw_error = wrap_to_pi(target_yaw - yaw_robot)`
  `yaw_rate = clamp(kp_yaw * yaw_error, -max_yaw_rate, max_yaw_rate)`
  `forward_speed = clamp(0.75 * lookahead_distance, 0.0, max_vx)`
  `command = smooth_command(last_command, (forward_speed * goal_scale * ramp, 0.0, yaw_rate))`

## I. Kinodynamic RRT / RRT-Lite

- `Workshop section title:` In geometric RRT, an edge is a line. In kinodynamic RRT-lite, an edge is the result of applying a command.
- `What to explain:` Kinodynamic RRT plans in `(x, y, yaw)` and expands the tree by rolling out candidate commands for a fixed duration with a simple analytic motion model.
- `Relevant files:` `kinodynamic_rrt_planner.py`, `ausros_planning_locomotion_demo.py`.
- `Exact line ranges:` `kinodynamic_rrt_planner.py:27-32`, `kinodynamic_rrt_planner.py:127-186`, `kinodynamic_rrt_planner.py:263-350`, `kinodynamic_rrt_planner.py:355-466`, `kinodynamic_rrt_planner.py:483-496`, `kinodynamic_rrt_planner.py:560-596`, `kinodynamic_rrt_planner.py:639-810`, `ausros_planning_locomotion_demo.py:1448-1538`, `ausros_planning_locomotion_demo.py:1544-1585`, `ausros_planning_locomotion_demo.py:2230-2261`.
- `Short excerpt:`

```python
world_vx = effective_command[0] * math.cos(state.yaw) - effective_command[1] * math.sin(state.yaw)
world_vy = effective_command[0] * math.sin(state.yaw) + effective_command[1] * math.cos(state.yaw)
state = KinoState(
    x=state.x + world_vx * step_dt,
    y=state.y + world_vy * step_dt,
    yaw=wrap_to_pi(state.yaw + effective_command[2] * step_dt),
)
```

- `What to point out:` The tree does not connect straight lines in free space. It connects reachable motion fragments generated by commands from a small action library.
- `Suggested live demo command:` `python rrt_policy_waypoint_poc.py --robot spot --mode waypoint --planner kino_rrt_lite --env envs/default_room.json --kino-step-duration 0.6 --kino-dt 0.1 --warmup-steps 200`
- `Expected participant observation:` The saved or logged plan is a sequence of velocity commands, not just a sequence of `(x, y)` waypoints.
- `Common question or warning:` `--planner kino_rrt` is only an alias. The code remaps it to `kino_rrt_lite` in `ausros_planning_locomotion_demo.py:597-600`.

## J. PPO-In-The-Loop Rollout

- `Workshop section title:` Policy-in-loop rollout is more faithful but slower.
- `What to explain:` The PPO rollout planner snapshots the current Spot policy/robot state, tries hypothetical command sequences by stepping the real policy and physics, scores those sequences, then restores the saved state.
- `Relevant files:` `ppo_rollout_planner.py`, `ausros_planning_locomotion_demo.py`.
- `Exact line ranges:` `ppo_rollout_planner.py:3-10`, `ppo_rollout_planner.py:55-67`, `ppo_rollout_planner.py:117-162`, `ppo_rollout_planner.py:165-393`, `ppo_rollout_planner.py:396-445`, `ausros_planning_locomotion_demo.py:1735-1751`, `ausros_planning_locomotion_demo.py:1978-2023`, `ausros_planning_locomotion_demo.py:2023-2096`, `ausros_planning_locomotion_demo.py:2465-2473`.
- `Short excerpt:`

```python
snapshot = snapshot_spot_policy_state(self.policy)
...
best_result = self.ppo_rollout_planner.plan(
    previous_command=self.mcts_held_command,
    evaluate_sequence=lambda command_sequence: self.ppo_rollout_evaluator.evaluate_rollout(...)
)
restore_spot_policy_state(self.policy, snapshot)
```

- `What to point out:` Hidden rollouts use `render=False` physics stepping. Visible PPO rollouts do not draw polylines like kinematic MCTS; instead they temporarily drive the viewport through hypothetical futures.
- `Suggested live demo command:` `python rrt_policy_waypoint_poc.py --robot spot --mode waypoint --planner mcts --mcts-rollout-model ppo --env envs/default_room.json --ppo-rollouts 8 --ppo-horizon 4 --warmup-steps 200`
- `Expected participant observation:` Planning updates become noticeably slower, but the predicted behavior is closer to what the real learned controller will do.
- `Common question or warning:` Full simulator cloning is `NOT FOUND`. The current implementation saves and restores articulation state, DOF state, and policy history in-place.

Hidden vs visible PPO rollout paths:

- Hidden rollout stepping: `ausros_planning_locomotion_demo.py:1994-2009`
- Visible rollout stepping: `ausros_planning_locomotion_demo.py:1978-1992`
- Switch between them: `ausros_planning_locomotion_demo.py:2011-2017`

## K. MCTS / MDP Model

- `Workshop section title:` MCTS searches short command futures, scores them, executes the first command, then replans.
- `What to explain:` The current file now performs UCB-style tree search over short command futures. Each simulation selects a command prefix with UCB, expands one action, completes the rest of the horizon with a rollout policy, scores that whole sequence, and backs the value up the tree.
- `Relevant files:` `mcts_command_planner.py`, `ausros_planning_locomotion_demo.py`, `ppo_rollout_planner.py`.
- `Exact line ranges:` `mcts_command_planner.py:3-22`, `mcts_command_planner.py:85-226`, `mcts_command_planner.py:300-390`, `mcts_command_planner.py:400-453`, `ausros_planning_locomotion_demo.py:1712-1733`, `ausros_planning_locomotion_demo.py:1764-1783`, `ausros_planning_locomotion_demo.py:1920-1972`, `ausros_planning_locomotion_demo.py:2297-2309`.
- `Short excerpt:`

```python
@dataclass
class _SequenceSearchNode:
    prefix_commands: tuple[Command, ...]
    visits: int = 0
    total_value: float = 0.0

def _ucb_score(parent, child, *, exploration_constant):
    ...

while current is not None:
    current.visits += 1
    current.total_value += normalized_value
    current = current.parent
```

- `What to point out:` This is now a real command-sequence MCTS in the workshop sense: explicit tree nodes, visit counts, UCB selection, expansion, rollout completion, and backup all live inside `mcts_command_planner.py`.
- `Suggested live demo command:` `python rrt_policy_waypoint_poc.py --robot spot --mode waypoint --planner mcts --mcts-rollout-model kinematic --mcts-render-rollouts --mcts-rollouts 120 --mcts-horizon 10 --warmup-steps 200`
- `Expected participant observation:` Every planning update picks one best first command, holds it briefly, then replans from the current observed robot pose.
- `Common question or warning:` The rollout policy still uses stochastic completion after tree expansion, so there is still randomness inside the simulations. The difference is that command prefixes are now chosen by UCB tree search instead of flat random sequence sampling.
- `Rollout-budget note:` `--mcts-rollouts` and `--ppo-rollouts` now mean total evaluated command sequences per planning call. When the budget is positive, the first evaluated sequence is the zero-command baseline.

Plain-English MDP summary for the current kinematic planner:

- `State:` `KinematicState(x, y, yaw)` in `mcts_command_planner.py:39-43`
- `Action:` One discrete command `(v_x, v_y, yaw_rate)` from `DEFAULT_ACTIONS` or the sanitized controller action set in `mcts_command_planner.py:27-35` and `ausros_planning_locomotion_demo.py:1373-1374`
- `Transition:` `_step` integrates one command for one rollout timestep using a simple heading-based motion model in `mcts_command_planner.py:133-137`
- `Reward:` Goal progress, goal bonus, obstacle clearance penalty, collision penalty, out-of-bounds penalty, yaw-rate penalty, command-change penalty, and optional path guidance in `mcts_command_planner.py:213-239`
- `Terminal condition:` Execution-side goal stop is in `ausros_planning_locomotion_demo.py:1923-1927`; unsafe rollouts are marked by penalties, but `_score_rollout` does not early-terminate on collision or out-of-bounds

If using PPO rollouts instead of the kinematic model:

- `Transition model:` real learned policy plus Isaac physics in `ppo_rollout_planner.py:313-379`
- `State snapshot for restore:` `PolicyStateSnapshot` in `ppo_rollout_planner.py:55-67`

## L. Participant Experiment Knobs

| Knob | Where in code | Safe values to try | What participants should observe | Possible failure modes |
| --- | --- | --- | --- | --- |
| Obstacle inflation for geometric RRT | `envs/*.json` `obstacle_inflation`, `rrt_2d_demo.py:28-33`, `rrt_2d_demo.py:183-193`, `rrt_planner.py:50-56` | `0.0`, `0.10`, `0.25`, scene default | Lower inflation makes RRT find tighter paths; higher inflation pushes paths away from obstacles | Too low: point-robot trap. Too high: no path found |
| Kinodynamic obstacle inflation | `ausros_planning_locomotion_demo.py:285-290`, `kinodynamic_rrt_planner.py:280-319` | `0.20` to `0.35` | Higher inflation makes kino plans more conservative | Too high: planner stalls. Too low: execution clips corners |
| Kinodynamic footprint radius | `ausros_planning_locomotion_demo.py:291-296`, `kinodynamic_rrt_planner.py:429-438` | `0.20` to `0.30` | Larger radius shrinks usable free space | Too large: false infeasibility. Too small: unrealistic clearance |
| Gap width / obstacle positions | `envs/narrow_passage.json:7-10` | Prefer widening the inferred physical gap above `1.0 m` before inflation if you want an easier demo | Wider gaps make sparse and pure pursuit both look better | Narrow gaps can make the lesson look like “policy failure” when it is really a scene-design choice |
| Follower type | `ausros_planning_locomotion_demo.py:222-227`, alias remap at `ausros_planning_locomotion_demo.py:601-604` | `sparse`, `pure_pursuit` | Pure pursuit tracks smoother than sparse | Sparse can oscillate or cut corners |
| Lookahead distance | `ausros_planning_locomotion_demo.py:228-233`, `followers/pure_pursuit.py:85-104` | `0.60`, `0.85`, `1.20` | Small lookahead hugs the path; large lookahead cuts corners more | Too small: twitchy. Too large: misses narrow gap |
| Velocity limits | `ausros_planning_locomotion_demo.py:253-255`, `ausros_planning_locomotion_demo.py:625-632`, `robot_policy_factory.py:48-75` | Lower first, especially `--max-vx 0.25-0.50` and `--max-yaw-rate 0.25-0.45` | Lower limits usually improve stability and path fidelity | Too high: controller overshoot. Too low: robot times out |
| H1 lateral velocity | `robot_policy_factory.py:67-74`, `ausros_planning_locomotion_demo.py:1345-1348` | `0.0` only in current branch | Good teaching example of robot-dependent command constraints | Any attempted lateral command is silently zeroed |
| Kinodynamic rollout horizon per edge | `ausros_planning_locomotion_demo.py:263-269`, `kinodynamic_rrt_planner.py:274-277`, `kinodynamic_rrt_planner.py:450-466` | `--kino-step-duration 0.4-0.8`, `--kino-dt 0.05-0.10` | Longer step duration produces coarser, longer motion primitives | Too coarse: hard to hit narrow turns |
| Kinematic MCTS rollout horizon | `ausros_planning_locomotion_demo.py:363-365`, `mcts_command_planner.py:142-226` | `--mcts-horizon 6-16`, `--mcts-dt 0.20-0.30` | Longer horizons look farther ahead | Too long: slower planning, over-penalized sequences |
| PPO rollout horizon | `ausros_planning_locomotion_demo.py:420-426`, `ppo_rollout_planner.py:397-445` | `--ppo-horizon 2-5`, `--ppo-rollouts 4-8` | More faithful but slower scoring | Too large: planning becomes too slow for live teaching |
| MCTS reward weights | `ausros_planning_locomotion_demo.py:379-395`, `mcts_command_planner.py:223-239` | Goal `4-8`, clearance `8-16`, path `0-6` | Higher goal weight is more aggressive; higher clearance weight is more cautious | Poor tuning can cause wall-hugging, freezing, or path ignorance |
| Robot type | `ausros_planning_locomotion_demo.py:193-195`, `robot_policy_factory.py:48-75` | `spot`, `anymal`, `h1` | Same planner can look very different across robots | `go2` is not supported in this branch |
| Visible vs hidden rollouts | `ausros_planning_locomotion_demo.py:409-431`, `ausros_planning_locomotion_demo.py:1865-1872`, `ausros_planning_locomotion_demo.py:2011-2017` | Kinematic: turn `--mcts-render-rollouts` on/off. PPO: use `--ppo-render-rollouts` sparingly | Visible kinematic rollouts are great for teaching; visible PPO rollouts are more disruptive | Too many rendered rollouts clutter the scene; visible PPO rollouts can be visually confusing |

## M. Demo Command Runbook

These commands match the current Isaac 5.1 CLI in `AusrosWS_isaac51`.

### 1. Geometric RRT with obstacle inflation = 0

```bash
cd /home/u7160740/Projects/AusrosWS_isaac51
python rrt_2d_demo.py \
  --env envs/narrow_passage.json \
  --inflation 0.0 \
  --save paths/narrow_passage_infl0.json
```

Optional execution check:

```bash
python rrt_policy_waypoint_poc.py \
  --robot spot \
  --mode waypoint \
  --planner rrt \
  --follower sparse \
  --env envs/narrow_passage.json \
  --path-file paths/narrow_passage_infl0.json \
  --warmup-steps 200
```

### 2. RRT + sparse follower

```bash
cd /home/u7160740/Projects/AusrosWS_isaac51
python rrt_policy_waypoint_poc.py \
  --robot spot \
  --mode waypoint \
  --planner rrt \
  --follower sparse \
  --env envs/narrow_passage.json \
  --path-file paths/narrow_passage_sparse_failure.json \
  --warmup-steps 200
```

### 3. RRT + pure pursuit

```bash
cd /home/u7160740/Projects/AusrosWS_isaac51
python rrt_policy_waypoint_poc.py \
  --robot spot \
  --mode waypoint \
  --planner rrt \
  --follower pure_pursuit \
  --env envs/narrow_passage.json \
  --path-file paths/narrow_passage_sparse_failure.json \
  --lookahead-distance 0.85 \
  --warmup-steps 200
```

### 4. Kinodynamic RRT-lite

```bash
cd /home/u7160740/Projects/AusrosWS_isaac51
python rrt_policy_waypoint_poc.py \
  --robot spot \
  --mode waypoint \
  --planner kino_rrt_lite \
  --env envs/default_room.json \
  --kino-step-duration 0.6 \
  --kino-dt 0.1 \
  --warmup-steps 200
```

### 5. PPO-in-the-loop rollout

```bash
cd /home/u7160740/Projects/AusrosWS_isaac51
python rrt_policy_waypoint_poc.py \
  --robot spot \
  --mode waypoint \
  --planner mcts \
  --mcts-rollout-model ppo \
  --env envs/default_room.json \
  --ppo-rollouts 8 \
  --ppo-horizon 4 \
  --ppo-command-duration 0.25 \
  --warmup-steps 200
```

### 6. Kinematic MCTS with visible rollouts

```bash
cd /home/u7160740/Projects/AusrosWS_isaac51
python rrt_policy_waypoint_poc.py \
  --robot spot \
  --mode waypoint \
  --planner mcts \
  --mcts-rollout-model kinematic \
  --env envs/default_room.json \
  --mcts-render-rollouts \
  --mcts-max-rendered-rollouts 20 \
  --mcts-rollouts 120 \
  --mcts-horizon 10 \
  --warmup-steps 200
```

### 7. Optional robot comparison

ANYmal:

```bash
cd /home/u7160740/Projects/AusrosWS_isaac51
python rrt_policy_waypoint_poc.py \
  --robot anymal \
  --mode waypoint \
  --planner rrt \
  --follower pure_pursuit \
  --env envs/zigzag_corridor.json \
  --path-file paths/zigzag_corridor_rrt.json \
  --warmup-steps 200
```

H1:

```bash
cd /home/u7160740/Projects/AusrosWS_isaac51
python rrt_policy_waypoint_poc.py \
  --robot h1 \
  --mode waypoint \
  --planner rrt \
  --follower pure_pursuit \
  --env envs/zigzag_corridor.json \
  --path-file paths/zigzag_corridor_rrt.json \
  --warmup-steps 200
```

`NOT SUPPORTED` in the current Isaac 5.1 branch:

```bash
python rrt_policy_waypoint_poc.py --robot go2 ...
```

Reason: `robot_policy_factory.py:11-16`.

## Slides-To-Code Map

| Slide/topic | File:lines | What to show | What to say |
| --- | --- | --- | --- |
| CLI and wrapper | `rrt_policy_waypoint_poc.py:1-9`, `ausros_planning_locomotion_demo.py:190-260` | Wrapper script and real parser | “This wrapper is thin. The real workshop switches live here.” |
| Robot factory | `robot_policy_factory.py:48-112` | Per-robot defaults and policy imports | “Robot choice changes command limits and policy class before planning even starts.” |
| Warmup handoff | `ausros_planning_locomotion_demo.py:2175-2187`, `ausros_planning_locomotion_demo.py:1376-1396` | Warmup then planning-start pose recording | “We deliberately wait, then record the true post-warmup pose as the planning start.” |
| Command interface | `ausros_planning_locomotion_demo.py:1343-1356`, `ausros_planning_locomotion_demo.py:2362-2366` | `_sanitize_command`, `_set_command`, `policy.forward` | “Planner outputs are commands, not legs.” |
| Scene and red blocks | `envs/narrow_passage.json:1-12`, `ausros_planning_locomotion_demo.py:1055-1063` | JSON obstacles and red visual boxes | “These are no-go regions in planning space, not just pretty geometry.” |
| Geometric RRT | `rrt_planner.py:123-196` | Sample, nearest, steer, edge check, goal connect | “RRT asks if a collision-free line path exists.” |
| Sparse follower | `followers/sparse.py:86-118` | Next-waypoint logic and yaw controller | “A valid path can still fail if the local controller is naive.” |
| Pure pursuit | `utils/geometry.py:27-46`, `followers/pure_pursuit.py:83-124` | Densification and lookahead selection | “Pure pursuit improves path execution without changing the global planner.” |
| Kino RRT-lite | `kinodynamic_rrt_planner.py:450-466`, `kinodynamic_rrt_planner.py:733-803` | Command rollout and tree expansion | “Now an edge is a rolled-out command, not a straight segment.” |
| Kinematic MCTS | `mcts_command_planner.py:169-324` | Rollout scoring and best-command selection | “Short command futures are scored, first command executed, then replanned.” |
| PPO rollouts | `ppo_rollout_planner.py:117-162`, `ausros_planning_locomotion_demo.py:2023-2089` | Snapshot, evaluate, restore | “More faithful because the real policy and physics are inside the loop.” |
| Branch limitations | `robot_policy_factory.py:11-16` | Go2 unavailable in Isaac 5.1 branch | “One honest caveat: Go2 is absent in this branch, so the multi-robot story currently means Spot, ANYmal, and H1.” |
