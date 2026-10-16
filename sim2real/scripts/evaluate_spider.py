"""How much does the trained leg brain help? Rhythm alone vs rhythm + brain.

    python -m scripts.evaluate_spider                    # runs/spider8/brain.pt
    python -m scripts.evaluate_spider --difficulty 1.0 --episodes 6

Same worlds for both (same random seeds): bumpy ground, slopes, shoves, random
physics. For each command it walks 10 s and reports how far off the commanded
speed and turn it was, how much the body tilted, and whether it fell.
"""

import argparse
import math

import numpy as np
import torch

from scripts.train_spider import LegBrain
from tasks.spider_walk import SpiderEnv

COMMANDS = {
    "forward": (0.10, 0.0, 0.0), "backward": (-0.10, 0.0, 0.0),
    "left": (0.0, 0.08, 0.0), "right": (0.0, -0.08, 0.0),
    "diagonal": (0.08, 0.05, 0.0), "turn left": (0.0, 0.0, 0.6),
    "walk + turn": (0.08, 0.0, -0.4), "stand still": (0.0, 0.0, 0.0),
}


def run(brain, cmd, difficulty, seed, steps=500):
    env = SpiderEnv(seed)
    env.difficulty = difficulty
    leg_obs, _ = env.reset()
    env.cmd = np.array(cmd, float)
    env.next_cmd = 10 ** 9
    ev, ew, tilt, fell = [], [], [], False
    for _ in range(steps):
        if brain is None:
            act = np.zeros((8, 3))
        else:
            with torch.no_grad():
                act = brain(torch.from_numpy(leg_obs)).numpy()
        (leg_obs, _), _, done, info = env.step(act)
        ev.append(info["err_v"]); ew.append(info["err_w"]); tilt.append(info["tilt"])
        if done:
            fell = True
            break
    return np.mean(ev), np.mean(ew), np.degrees(np.mean(tilt)), np.degrees(np.max(tilt)), fell


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--brain", default="runs/spider8/brain.pt")
    ap.add_argument("--difficulty", type=float, default=1.0)
    ap.add_argument("--episodes", type=int, default=6)
    args = ap.parse_args()
    s = torch.load(args.brain, weights_only=False)
    brain = LegBrain()
    brain.load_state_dict(s["actor"])
    brain.eval()
    print(f"Brain from iteration {s['iteration']} ({s['steps']:,} steps, training difficulty {s['difficulty']:.2f}); "
          f"tested at difficulty {args.difficulty}")
    print(f"{'command':12} | {'rhythm alone':^40} | {'rhythm + brain':^40}")
    print(f"{'':12} | {'speed err  turn err  tilt avg/max  falls':40} | {'speed err  turn err  tilt avg/max  falls':40}")
    tot = {None: [], "brain": []}
    for name, cmd in COMMANDS.items():
        row = []
        for key, b in ((None, None), ("brain", brain)):
            r = [run(b, cmd, args.difficulty, 1000 + k) for k in range(args.episodes)]
            ev, ew, ta, tm = (np.mean([x[i] for x in r]) for i in range(4))
            falls = sum(x[4] for x in r)
            tot[key].append((ev, ew, ta, falls))
            row.append(f"{ev * 100:5.1f} cm/s {ew:5.2f} r/s {ta:4.1f}/{tm:4.1f} deg {falls:2d}/{args.episodes}")
        print(f"{name:12} | {row[0]:40} | {row[1]:40}")
    for key, label in ((None, "rhythm alone"), ("brain", "rhythm + brain")):
        a = np.array(tot[key])
        print(f"{label:15} average: speed err {a[:, 0].mean() * 100:.1f} cm/s, turn err {a[:, 1].mean():.2f} rad/s, "
              f"tilt {a[:, 2].mean():.1f} deg, falls {int(a[:, 3].sum())}")


if __name__ == "__main__":
    main()
