"""Does a brain drive smoothly? Accuracy and command jitter, side by side.

    python -m scripts.evaluate_smooth --runs goals_nolaser goals_smooth1 goals_smooth4

Each brain gets the same speed / turn / speed+turn / stop goals in the same
randomized worlds (8 s each; scored on the second half, like training).
  on target   share of the second half spent on target
  jitter      average change of the motor command per 20 ms step (applied,
              after the slew limit). Smooth driving is ~0.01; a command that
              flips back and forth every step is 0.1 or more.
  flips       share of steps where the motor command's change reverses
              direction (up-down-up...): the buzzing pattern

Results (Oct 15, 80 goals each, 400k training steps, --smooth = penalty on the
change of the applied commands):
  brain            on target   jitter   flips
  goals_nolaser          83%    0.244     97%   (the old Feather brain)
  goals_smooth1          77%    0.238     94%   (penalty too weak: still buzzes)
  goals_smooth4          83%    0.059     67%   (same accuracy, 4x less jitter)
goals_smooth4 is the Feather's brain now (hardware/brain; same inputs and
layer sizes as the old one, which is kept in hardware/brain_old).
"""

import argparse

import numpy as np
import torch

from tasks.sensor_goals import GOAL_SECONDS, SensorGoals, load_goal_brain, sample_goal


def evaluate(run, episodes, seed0=1000):
    env, goals, act = load_goal_brain(f"runs/{run}")
    rng = np.random.default_rng(seed0)
    on, jit, flips = [], [], []
    steps = round(GOAL_SECONDS / 0.02)
    for k in range(episodes):
        obs, _ = env.reset(seed=seed0 + k)
        name, target, mask = sample_goal(rng, goals.features(obs))
        if mask[2]:  # approach goals need a laser; these brains have none
            continue
        cmds, hits = [], []
        for t in range(steps):
            obs, *_ = env.step(act(obs, target, mask))
            cmds.append(env.unwrapped.last_action[0])
            if t >= steps // 2:
                hits.append(SensorGoals.on_target(goals.features(obs), target, mask))
        d = np.diff(cmds)
        on.append(np.mean(hits))
        jit.append(np.mean(np.abs(d)))
        flips.append(np.mean(np.sign(d[1:]) * np.sign(d[:-1]) < 0))
    return np.mean(on), np.mean(jit), np.mean(flips), len(on)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", nargs="+", default=["goals_nolaser", "goals_smooth1", "goals_smooth4"])
    parser.add_argument("--episodes", type=int, default=80)
    args = parser.parse_args()
    torch.set_num_threads(2)
    print(f"{'brain':16} {'on target':>9} {'jitter':>8} {'flips':>7}  goals")
    for run in args.runs:
        on, jit, flip, n = evaluate(run, args.episodes)
        print(f"{run:16} {on:9.0%} {jit:8.3f} {flip:7.0%}  {n}", flush=True)


if __name__ == "__main__":
    main()
