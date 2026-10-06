"""Phase 6: how well do the goal brains carry out orders?

Run from the sim2real folder (after training):
    python -m scripts.evaluate_goals
    python -m scripts.evaluate_goals --runs goals goals_curious

Each brain gets the same goals in the same worlds, starting from rest. A goal
lasts 8 s; the score is how much of the second half it spent on target.
Approach goals ("stop X cm from what's in front") are given once something is
in front: first the brain is told to roll forward until its laser sees a wall
or object. "New goals" are values it never practiced (outside training ranges).
"""

import argparse
from pathlib import Path

import numpy as np

from tasks.sensor_goals import (GOAL_SECONDS, GOAL_TYPES, SensorGoals, load_goal_brain,
                                sees_something)

# Never practiced: faster than 8 rad/s, a sharper turn, stopping farther away.
NEW_GOALS = {
    "speed 10 rad/s": ([10, 0, 0, 0], [1, 0, 0, 0]),
    "speed -10 rad/s": ([-10, 0, 0, 0], [1, 0, 0, 0]),
    "turn left 1.4": ([0, 1.4, 0, 0], [0, 1, 0, 0]),
    "approach 0.8 m": ([0, 0, 0.8, 0], [1, 0, 1, 1]),
}


def run_goal(env, goals, act, seed, target, mask):
    target, mask = np.array(target, np.float32), np.array(mask, np.float32)
    obs, _ = env.reset(seed=seed)
    if mask[2]:  # approach: first roll forward until something is in front
        roll = (np.array([3, 0, 0, 0], np.float32), np.array([1, 0, 0, 0], np.float32))
        for _ in range(400):
            if sees_something(goals.features(obs)):
                break
            obs, *_ = env.step(act(obs, *roll))
    steps = round(GOAL_SECONDS / 0.02)
    hits = []
    for t in range(steps):
        obs, *_ = env.step(act(obs, target, mask))
        if t >= steps // 2:
            hits.append(SensorGoals.on_target(goals.features(obs), target, mask))
    return np.mean(hits)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", nargs="+",
                        default=[p.name for p in sorted(Path("runs").glob("goals*"))
                                 if (p / "brain.pt").exists()])
    parser.add_argument("--goals", type=int, default=20, help="tries per goal type")
    args = parser.parse_args()

    brains = {name: load_goal_brain(f"runs/{name}") for name in args.runs}
    env, goals, _ = next(iter(brains.values()))
    brains["random"] = (env, goals, lambda obs, target, mask: env.action_space.sample())

    tests = {}
    rng = np.random.default_rng(123)
    has_laser = all(goals.distance is not None for _, goals, _ in brains.values())
    for name, make in GOAL_TYPES.items():
        if name == "approach" and not has_laser:
            continue
        tests[name] = [make(rng) for _ in range(args.goals)]
    for name, goal in NEW_GOALS.items():
        if goal[1][2] and not has_laser:
            continue
        tests["new: " + name] = [goal] * (args.goals // 2)

    print(f"Time on target (second half of each 8 s goal, {args.goals} tries per type):\n")
    print(f"{'':22}" + "".join(f"{name:>16}" for name in brains))
    totals = {name: [] for name in brains}
    for test, goal_list in tests.items():
        row = f"{test:22}"
        for name, (env, goals, act) in brains.items():
            score = np.mean([run_goal(env, goals, act, 1000 + i, *goal)
                             for i, goal in enumerate(goal_list)])
            totals[name].append(score)
            row += f"{score:>16.0%}"
        print(row, flush=True)
    n = sum(not test.startswith("new:") for test in tests)
    print(f"\n{'average, practiced':22}" + "".join(f"{np.mean(t[:n]):>16.0%}"
                                                 for t in totals.values()))
    print(f"{'average, new goals':22}" + "".join(f"{np.mean(t[n:]):>16.0%}"
                                                 for t in totals.values()))


if __name__ == "__main__":
    main()
