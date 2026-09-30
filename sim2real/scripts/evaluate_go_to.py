"""Measure how well the trained brain reaches targets, vs. a random brain.

Run from the sim2real folder (after training):
    python -m scripts.evaluate_go_to
Also saves outputs/go_to_paths.png: the paths it drove, seen from above.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from stable_baselines3 import SAC

from tasks.go_to import env_for_brain


def run_episodes(env, act, episodes, seed):
    successes, times, paths = 0, [], []
    for i in range(episodes):
        obs, info = env.reset(seed=seed + i)  # same targets for every brain we test
        path = [info["privileged"]["position"][:2]]
        done = False
        while not done:
            obs, _, terminated, truncated, info = env.step(act(obs))
            path.append(info["privileged"]["position"][:2])
            done = terminated or truncated
        if info["is_success"]:
            successes += 1
            times.append(env.unwrapped.steps * 0.02)
        paths.append((np.array(path), env.get_wrapper_attr("target").copy()))
    return successes / episodes, (np.mean(times) if times else float("nan")), paths


def plot_paths(paths, reach_radius):
    fig, ax = plt.subplots(figsize=(7, 7))
    for path, target in paths:
        line, = ax.plot(path[:, 0], path[:, 1], lw=1)
        ax.add_patch(plt.Circle(target, reach_radius, color=line.get_color(), alpha=0.3))
    ax.plot(0, 0, "ko")
    ax.set_aspect("equal")
    ax.grid(alpha=0.3)
    ax.set_title("Trained brain: start (black dot) to targets (circles)")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    out = Path("outputs") / "go_to_paths.png"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=120)
    print(f"Saved {out}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="runs/go_to/model.zip")
    parser.add_argument("--episodes", type=int, default=50)
    args = parser.parse_args()

    env = env_for_brain(args.model)
    model = SAC.load(args.model, device="cpu")

    rate, secs, paths = run_episodes(
        env, lambda obs: model.predict(obs, deterministic=True)[0], args.episodes, seed=1000)
    print(f"Trained brain: reached {rate:.0%} of targets, average {secs:.1f} s each")

    rate, secs, _ = run_episodes(env, lambda obs: env.action_space.sample(),
                                 args.episodes, seed=1000)
    print(f"Random brain:  reached {rate:.0%} of targets")

    n_params = sum(p.numel() for p in model.policy.actor.parameters())
    print(f"\nBrain size: {n_params:,} numbers = {n_params * 4 / 1024:.0f} KB "
          f"(an ESP32 has ~500 KB of RAM)")

    plot_paths(paths[:12], env.get_wrapper_attr("reach_radius"))


if __name__ == "__main__":
    main()
