"""Train and test the learned bump sense (see brain/bump.py).

Run from the sim2real folder:
    python -m scripts.train_bump            # ~5 min
    python -m scripts.train_bump --laser    # for a ball that has the laser

The ball drives around randomly in the walls + objects world (random physics,
random start spots); the simulation labels every moment it touches something.
Saves runs/bump/detector.pt and prints how well it catches bumps it never saw.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from brain.bump import HISTORY, BumpDetector, touching
from envs.memory import FrameStack
from envs.robot_env import make_ball_env

STEPS_PER_EPISODE = 600


def collect(episodes, seed, laser):
    """Random driving: a new random command every 0.8-3 s."""
    env = FrameStack(make_ball_env(stage=3, randomize=True, laser=laser, random_start=True),
                     HISTORY)
    rng = np.random.default_rng(seed)
    obs_list, touch_list = [], []
    for episode in range(episodes):
        obs, _ = env.reset(seed=seed + episode)
        action, next_change = np.zeros(2), 0
        for t in range(STEPS_PER_EPISODE):
            if t == next_change:
                action = np.array([rng.uniform(0.1, 0.9) * rng.choice([-1, 1]),
                                   rng.uniform(-0.8, 0.8)])
                next_change = t + int(rng.integers(40, 150))
            obs, *_ = env.step(action)
            obs_list.append(obs)
            touch_list.append(touching(env))
    return np.array(obs_list, np.float32), np.array(touch_list)


def report(prob, touch, threshold):
    """Per-step and per-bump scores. A bump counts as caught if the detector
    fires within 0.3 s of the contact starting."""
    alarm = prob > threshold
    starts = np.flatnonzero(touch & ~np.roll(touch, 1))
    lengths = [np.argmin(touch[s:]) if not touch[s:].all() else len(touch) - s for s in starts]
    caught = np.array([alarm[s:s + 15].any() for s in starts])
    solid = np.array(lengths) >= 10  # contacts lasting 0.2 s or more
    alarm_starts = np.flatnonzero(alarm & ~np.roll(alarm, 1))
    false = sum(not touch[max(0, a - 15):a + 15].any() for a in alarm_starts)
    minutes = len(touch) * 0.02 / 60
    precision = (alarm & touch).sum() / max(alarm.sum(), 1)
    print(f"  threshold {threshold}: right {precision:.0%} of the time it says 'bump' | "
          f"caught {caught.mean():.0%} of all bumps, {caught[solid].mean():.0%} of solid ones "
          f"(0.2 s+) | false alarms {false / minutes:.1f} per minute")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=150)
    parser.add_argument("--laser", action="store_true")
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.manual_seed(0)

    print("Collecting driving data...")
    obs, touch = collect(args.episodes, 0, args.laser)
    test_obs, test_touch = collect(40, 10_000, args.laser)  # never seen in training
    print(f"  {len(obs):,} training steps, touching something {touch.mean():.0%} of the time")

    detector = BumpDetector(obs.shape[1])
    optimizer = torch.optim.Adam(detector.parameters(), lr=1e-3)
    x, y = torch.as_tensor(obs), torch.as_tensor(touch, dtype=torch.float32)
    print("Training...")
    for _ in range(6000):
        i = torch.randint(0, len(x), (512,))
        loss = F.binary_cross_entropy_with_logits(detector(x[i]), y[i])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    print("On driving it never saw:")
    prob = detector.probability(test_obs)
    for threshold in (0.5, 0.7, 0.9):
        report(prob, test_touch, threshold)

    run_dir = Path("runs") / ("bump_laser" if args.laser else "bump")
    run_dir.mkdir(parents=True, exist_ok=True)
    torch.save(detector.state_dict(), run_dir / "detector.pt")
    (run_dir / "config.json").write_text(json.dumps({"history": HISTORY, "laser": args.laser,
                                                     "obs_dim": int(obs.shape[1])}))
    print(f"Saved {run_dir / 'detector.pt'}")


if __name__ == "__main__":
    main()
