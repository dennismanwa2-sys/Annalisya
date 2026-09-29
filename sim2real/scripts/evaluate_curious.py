"""How did curiosity do in the curriculum? Compares every runs/curriculum_*/ run.

Run from the sim2real folder (after training):
    python -m scripts.evaluate_curious

Prints how the finished brains behave in the objects world, and saves
outputs/curriculum.png with exploration, surprise and jerk over training.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from brain.sac import Actor
from envs.robot_env import make_ball_env
from worlds.stages import OBJECTS, STAGE_NAMES

EPISODES = 5
LABELS = {"random": "random actions", "none": "no curiosity (SAC randomness only)",
          "error": "naive curiosity (prediction error)",
          "disagreement": "curiosity (ensemble disagreement)"}
COLORS = {"random": "tab:gray", "none": "tab:green", "error": "tab:red",
          "disagreement": "tab:blue"}


def read_log(run):
    return np.genfromtxt(Path("runs") / f"curriculum_{run}" / "progress.csv",
                         delimiter=",", names=True)


def behave(act, stage=3):
    """Run a brain in a world with objects. How far did it roll, how much did
    it push things around, and how jerky were its motor commands?"""
    env = make_ball_env(stage=stage)
    rolled, pushed, jerks = [], [], []
    for i in range(EPISODES):
        obs, info = env.reset(seed=3000 + i)
        objects = [env.model.body(name).id for name in OBJECTS]
        start_objects = env.data.xpos[objects, :2].copy()
        path = [info["privileged"]["position"][:2]]
        truncated = False
        while not truncated:
            action = act(obs)
            jerks.append(np.abs(action - obs[-2:]).sum())
            obs, _, _, truncated, info = env.step(action)
            path.append(info["privileged"]["position"][:2])
        rolled.append(np.linalg.norm(np.diff(path, axis=0), axis=1).sum())
        pushed.append(np.linalg.norm(env.data.xpos[objects, :2] - start_objects, axis=1).sum())
    return np.mean(rolled), np.mean(pushed), np.mean(jerks)


def main():
    env = make_ball_env()
    runs = sorted(p.parent.name.removeprefix("curriculum_")
                  for p in Path("runs").glob("curriculum_*/progress.csv"))
    brains = {}
    for run in runs:
        if run == "random":
            brains[run] = lambda obs: env.action_space.sample()
            continue
        actor = Actor(env.observation_space.shape[0], env.action_space.shape[0])
        ckpt = torch.load(Path("runs") / f"curriculum_{run}" / "brain.pt", weights_only=False)
        actor.load_state_dict(ckpt["actor"])
        brains[run] = lambda obs, a=actor: a(torch.as_tensor(obs)[None])[0][0].detach().numpy()

    print(f"Finished brains in the objects world ({EPISODES} episodes of 20 s):\n")
    print(f"{'brain':38} {'rolled':>8} {'pushed objects':>15} {'jerk':>6}")
    for run, act in brains.items():
        rolled, pushed, jerk = behave(act)
        print(f"{LABELS.get(run, run):38} {rolled:6.1f} m {pushed:13.2f} m {jerk:6.2f}")

    print("\nDuring training:")
    fig, axes = plt.subplots(1, 3, figsize=(17, 5))
    for run in runs:
        log = read_log(run)
        k = log["step"] / 1000
        color = COLORS.get(run)
        axes[0].plot(k, log["coverage_cells"], color=color, label=LABELS.get(run, run))
        axes[1].plot(k, log["recent_surprise"], color=color)
        axes[2].plot(k, log["jerk"], color=color)
        unlocks = [int(log["step"][i]) for i in range(1, len(log))
                   if log["stage"][i] > log["stage"][i - 1]]
        for u in unlocks:
            for ax in axes:
                ax.axvline(u / 1000, color=color, lw=0.8, ls=":")
        print(f"  {LABELS.get(run, run):38} body states {int(log['coverage_cells'][-1]):7,}"
              f" | stages unlocked at steps {', '.join(f'{u:,}' for u in unlocks) or '-'}")
    axes[0].set(title="Body states experienced (dotted = next stage unlocked)",
                xlabel="training step (thousands)", ylabel="grid cells visited")
    axes[0].legend(fontsize=8)
    axes[1].set(title="Recent surprise (ensemble disagreement)",
                xlabel="training step (thousands)", yscale="log")
    axes[2].set(title="Jerk: average change in motor commands per step",
                xlabel="training step (thousands)")
    fig.tight_layout()
    out = Path("outputs") / "curriculum.png"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=110)
    print(f"\nStages: {', '.join(f'{s} = {n}' for s, n in STAGE_NAMES.items())}")
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
