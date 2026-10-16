"""Step 2 of mapping: how far off does dead reckoning get?

Run from the sim2real folder (needs a trained no-laser goal brain):
    python -m scripts.test_odometry
    python -m scripts.test_odometry --stage 3 --scale 1.1

The brain drives around following random speed/turn goals while dead
reckoning (brain/odometry.py) guesses the position from sensors only; the
simulation knows the truth. Prints the error as a share of distance travelled
and saves outputs/odometry.png (true vs. guessed paths).
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from brain.odometry import DeadReckoning
from tasks.sensor_goals import load_goal_brain, sample_goal


def run(env, act, odometry, seed, steps):
    obs, info = env.reset(seed=seed)
    rng = np.random.default_rng(seed)
    start, start_heading = info["privileged"]["position"][:2].copy(), info["privileged"]["heading"]
    turn = np.array([[np.cos(-start_heading), -np.sin(-start_heading)],
                     [np.sin(-start_heading), np.cos(-start_heading)]])
    odometry.reset()
    true_path, guess_path, heading_error = [np.zeros(2)], [np.zeros(2)], []
    for t in range(steps):
        if t % 250 == 0:
            _, target, mask = sample_goal(rng)
        obs, _, _, truncated, info = env.step(act(obs, target, mask))
        x, y, heading = odometry.update(obs)
        truth = info["privileged"]
        true_path.append(turn @ (truth["position"][:2] - start))
        guess_path.append(np.array([x, y]))
        error = (heading - (truth["heading"] - start_heading) + np.pi) % (2 * np.pi) - np.pi
        heading_error.append(abs(error))
        if truncated:
            break
    return np.array(true_path), np.array(guess_path), np.degrees(heading_error[-1])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", default="goals_nolaser")
    parser.add_argument("--stage", type=int, default=1)
    parser.add_argument("--episodes", type=int, default=12)
    parser.add_argument("--scale", type=float, default=1.0, help="speed calibration factor")
    args = parser.parse_args()
    torch.set_num_threads(2)

    env, goals, act = load_goal_brain(f"runs/{args.run}", stage=args.stage)
    robot = env.unwrapped
    odometry = DeadReckoning(robot.obs_names, goals.frames, robot.body.p.shell_radius,
                             speed_scale=args.scale)
    rows, paths = [], []
    for episode in range(args.episodes):
        true_path, guess_path, heading_err = run(env, act, odometry, 100 + episode, 1200)
        travelled = np.linalg.norm(np.diff(true_path, axis=0), axis=1).sum()
        end_error = np.linalg.norm(true_path[-1] - guess_path[-1])
        guessed = odometry.travelled
        rows.append((travelled, end_error, heading_err, guessed / travelled))
        paths.append((true_path, guess_path))

    rows = np.array(rows)
    print(f"Over {args.episodes} drives of 24 s (stage {args.stage}, speed scale {args.scale}):")
    print(f"  distance travelled: {rows[:, 0].mean():.1f} m on average")
    print(f"  position error at the end: {rows[:, 1].mean():.2f} m "
          f"= {np.mean(rows[:, 1] / rows[:, 0]):.0%} of the distance")
    print(f"  heading error at the end: {rows[:, 2].mean():.0f} degrees")
    print(f"  distance it thought it rolled / true distance: {rows[:, 3].mean():.2f} "
          f"(1.00 = perfect; use 1/this as --scale to calibrate)")

    fig, axes = plt.subplots(2, 3, figsize=(12, 8))
    for ax, (true_path, guess_path) in zip(axes.flat, paths):
        ax.plot(*true_path.T, "k-", lw=1.5, label="true path")
        ax.plot(*guess_path.T, "-", color="tab:orange", lw=1.5, label="dead reckoning")
        ax.plot(0, 0, "ko")
        ax.set_aspect("equal")
        ax.grid(alpha=0.3)
    axes.flat[0].legend(loc="best", fontsize=8)
    fig.suptitle("Dead reckoning (orange) vs. where the ball really went (black)")
    out = Path("outputs") / "odometry.png"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=110)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
