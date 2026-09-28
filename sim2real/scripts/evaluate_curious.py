"""Did curiosity make the ball explore more of what its body can do?

Run from the sim2real folder (after training one or more curious runs):
    python -m scripts.evaluate_curious

Compares a random brain with every runs/curious_*/brain.pt it finds, and saves
outputs/curiosity.png.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from brain.sac import Actor
from envs.robot_env import make_ball_env
from scripts.train_curious import COVERAGE, Coverage

EPISODES = 10
LABELS = {"random": "random actions", "none": "no curiosity (SAC randomness only)",
          "error": "naive curiosity (prediction error)",
          "disagreement": "curiosity (ensemble disagreement)"}
COLORS = {"random": "tab:gray", "none": "tab:green", "error": "tab:red",
          "disagreement": "tab:blue"}


def read_log(name):
    return np.genfromtxt(Path("runs") / f"curious_{name}" / "progress.csv",
                         delimiter=",", names=True)


def behave(env, act):
    """Run a brain for EPISODES x 20 s. Returns what it explored."""
    coverage = Coverage(env.obs_names)
    idx = [env.obs_names.index(name) for name in COVERAGE]
    states, distances, speeds = [], [], []
    for i in range(EPISODES):
        obs, info = env.reset(seed=2000 + i)
        start = info["privileged"]["position"][:2]
        truncated = False
        while not truncated:
            obs, _, _, truncated, info = env.step(act(obs))
            clean = env.body.read_sensors(env.model, env.data)
            coverage.add(clean)
            states.append(clean[idx])
            speeds.append(np.linalg.norm(info["privileged"]["velocity"][:2]))
        distances.append(np.linalg.norm(info["privileged"]["position"][:2] - start))
    return {"cells": len(coverage.cells), "distance": np.mean(distances),
            "moving": np.mean(np.array(speeds) > 0.1), "top_speed": np.max(speeds),
            "states": np.array(states)}


def main():
    env = make_ball_env()
    brains = {"random": lambda obs: env.action_space.sample()}
    runs = {p.parent.name.removeprefix("curious_"): p
            for p in sorted(Path("runs").glob("curious_*/brain.pt"))}
    for name, path in runs.items():
        actor = Actor(env.observation_space.shape[0], env.action_space.shape[0])
        actor.load_state_dict(torch.load(path, weights_only=False)["actor"])
        brains[name] = lambda obs, a=actor: a(torch.as_tensor(obs)[None])[0][0].detach().numpy()

    print(f"Behavior over {EPISODES} episodes of 20 s each:\n")
    print(f"{'brain':38} {'body states':>11} {'moving':>7} {'distance':>9} {'top speed':>10}")
    results = {}
    for name, act in brains.items():
        r = results[name] = behave(env, act)
        print(f"{LABELS.get(name, name):38} {r['cells']:>11,} {r['moving']:>7.0%} "
              f"{r['distance']:>7.1f} m {r['top_speed']:>6.2f} m/s")

    fig, axes = plt.subplots(1, 3, figsize=(17, 5))
    # 1. Exploration during training.
    for name in runs:
        log = read_log(name)
        axes[0].plot(log["step"] / 1000, log["coverage_cells"], color=COLORS.get(name),
                     label=LABELS.get(name, name))
    axes[0].set(title="Body states experienced during training",
                xlabel="training step (thousands)", ylabel="grid cells visited")
    axes[0].legend(fontsize=8)
    # 2. The noisy-TV check: does the curiosity signal fade as things get familiar?
    for name in ("error", "disagreement"):
        if name in runs:
            log = read_log(name)
            log = log[log["raw_curiosity"] > 0]
            axes[1].plot(log["step"] / 1000, log["raw_curiosity"] / log["raw_curiosity"][0],
                         color=COLORS[name], label=LABELS[name])
    axes[1].set(title="Curiosity signal (relative to its start)",
                xlabel="training step (thousands)", yscale="log")
    axes[1].legend(fontsize=8)
    # 3. What the trained brains actually do.
    for name in ("random", "disagreement"):
        if name in results:
            s = results[name]["states"]
            axes[2].scatter(s[:, 0], s[:, 2], s=1, alpha=0.3, color=COLORS[name],
                            label=LABELS[name])
    axes[2].set(title="States visited after training", xlabel="drive speed (rad/s)",
                ylabel="pendulum tilt (gravity_x)")
    axes[2].legend(fontsize=8, markerscale=10)
    fig.tight_layout()
    out = Path("outputs") / "curiosity.png"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=110)
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
