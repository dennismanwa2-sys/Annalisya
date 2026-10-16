"""3D replays of the trained spider: brain on vs. rhythm alone, same worlds.

    python -m scripts.spider_replays            # latest runs/spider8/brain.pt

Writes hardware/spider/spider_trained.html (from trained_template.html).
Scenes: forward over 4 cm bumps, sideways, turning in place, walking up a 15
degree slope, getting shoved (15 N every 2 s), climbing over rocks, soft soil,
being dropped from 15 cm, and walking with 1-2 limp legs. Design physics, fixed seeds.
"""

import json
import math
from pathlib import Path

import numpy as np
import torch

from scripts.train_spider import LegBrain
from tasks.spider_walk import HF_N, HF_R, SpiderEnv

OUT = Path("hardware/spider")
SCENES = [
    ("bumps", "Forward over bumps", (0.10, 0.0, 0.0), {"bumps": 0.04, "slope": 0}),
    ("sideways", "Sideways on bumps", (0.0, 0.08, 0.0), {"bumps": 0.03, "slope": 0}),
    ("turn", "Turning in place", (0.0, 0.0, 0.6), {"bumps": 0.03, "slope": 0}),
    ("uphill", "Uphill, 15 degrees", (0.08, 0.0, 0.0), {"bumps": 0.01, "slope": 15, "slope_dir": math.pi}),
    ("shoved", "Getting shoved", (0.06, 0.0, 0.0), {"bumps": 0.0, "slope": 0, "push": 15.0}),
    ("rocks", "Climbing over rocks", (0.10, 0.0, 0.0), {"bumps": 0.01, "slope": 0, "rocks": 1}),
    ("soil", "Soft soil", (0.08, 0.0, 0.0), {"bumps": 0.02, "slope": 0, "soft": 1}),
    ("drop", "Dropped from 15 cm", (0.06, 0.0, 0.0), {"bumps": 0.0, "slope": 0, "drop": 0.15}),
    ("limp", "1-2 limp legs", (0.08, 0.0, 0.0), {"bumps": 0.01, "slope": 0, "lame": 1}),
]
SECONDS = 10.0
FPS = 30


def record(brain, cmd, scene, seed):
    env = SpiderEnv(seed)
    env.scene = {**scene, "nominal": True}
    env.difficulty = 0.0
    leg_obs, _ = env.reset()
    env.cmd = np.array(cmd, float)
    env.next_cmd = 10 ** 9
    env.next_push = 50 if "push" in scene else 10 ** 9
    start = env.data.qpos[:2].copy()
    frames = {"pos": [], "quat": [], "q": [], "push": []}
    ev, ew, tilt, fell = [], [], [], False
    every = round(50 / FPS) if 50 % FPS == 0 else None
    t_next = 0.0
    for k in range(int(SECONDS / 0.02)):
        t = k * 0.02
        if t >= t_next - 1e-9:
            d = env.data
            frames["pos"].append([round(v * 1000, 1) for v in d.qpos[:3]])
            frames["quat"].append([round(float(v), 4) for v in d.qpos[3:7]])
            frames["q"].append([round(float(v), 3) for v in d.qpos[env.jq]])
            frames["push"].append([round(float(v), 1) for v in env.push_force] if env.push_left > 0 else 0)
            t_next += 1 / FPS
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
    # ground patch around the start (+-1.2 m), in mm
    c = int(round((start[1] + HF_R) / (2 * HF_R) * (HF_N - 1)))
    r = int(round((start[0] + HF_R) / (2 * HF_R) * (HF_N - 1)))
    half = 48
    patch = env.height[c - half:c + half + 1, r - half:r + half + 1]
    cell = 2 * HF_R / (HF_N - 1)
    ground = {"x0": (r - half) * cell - HF_R, "y0": (c - half) * cell - HF_R, "cell": cell,
              "n": 2 * half + 1, "h": [round(float(v) * 1000, 1) for v in patch.ravel()]}
    m = env.model
    rocks = [[*(m.geom_pos[i] * 1000).round(1).tolist(), *(m.geom_size[i] * 1000).round(1).tolist(),
              round(float(np.degrees(2 * math.atan2(m.geom_quat[i][3], m.geom_quat[i][0]))), 1)]
             for i in range(m.ngeom) if (m.geom(i).name or "").startswith("rock")]
    g = env.model.opt.gravity
    moved = (np.array(frames["pos"][-1][:2]) - np.array(frames["pos"][0][:2])) / 1000
    stats = {"speed_err": round(float(np.mean(ev)) * 100, 1), "turn_err": round(float(np.mean(ew)), 2),
             "tilt": round(float(np.degrees(np.mean(tilt))), 1), "tilt_max": round(float(np.degrees(np.max(tilt))), 1),
             "fell": fell, "moved_m": [round(float(v), 2) for v in moved]}
    return {**frames, "ground": ground, "rocks": rocks, "lame": [int(i) for i in env.lame], "gravity": [float(v) for v in g / np.linalg.norm(g)], "stats": stats,
            "layout": [[n, [m[0] * 1000, m[1] * 1000], a] for n, m, a in env.legs]}


def main(brain_path="runs/spider8/brain.pt"):
    s = torch.load(brain_path, weights_only=False)
    brain = LegBrain()
    brain.load_state_dict(s["actor"])
    brain.eval()
    scenes = []
    for i, (key, title, cmd, scene) in enumerate(SCENES):
        on = record(brain, cmd, scene, 500 + i)
        off = record(None, cmd, scene, 500 + i)
        scenes.append({"key": key, "title": title, "cmd": cmd, "brain": on, "rhythm": off})
        print(f"{title:22} brain: {on['stats']}  |  rhythm alone: {off['stats']}")
    info = {"iteration": s["iteration"], "steps": s["steps"], "difficulty": round(s["difficulty"], 2),
            "hours": round(s.get("elapsed", 0) / 3600, 1)}
    data = {"info": info, "scenes": scenes, "fps": FPS}
    page = (OUT / "trained_template.html").read_text().replace("__DATA__", json.dumps(data, separators=(",", ":")))
    (OUT / "spider_trained.html").write_text(page)
    print(f"Saved {OUT / 'spider_trained.html'} ({len(page) / 1024:.0f} KB), brain at iteration {info['iteration']}")


if __name__ == "__main__":
    main()
