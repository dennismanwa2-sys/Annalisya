"""Export the trained brains for the Feather (hardware/mlp.py runs them).

Run from the sim2real folder:
    python -m scripts.export_brain
    python -m scripts.export_brain --run goals_nolaser --out hardware/brain_old

Writes hardware/brain/: actor.bin/.json (the smooth no-laser goal brain, goals_smooth4), bump.bin/
.json (the bump sense), and check.json (a few real inputs from the simulation
with the answers PyTorch gives, so the Feather can check its own math).
"""

import argparse
import json
import struct
from pathlib import Path

import numpy as np
import torch

from brain.bump import BumpDetector
from tasks.sensor_goals import SensorGoals, load_goal_brain, sample_goal

def export(state, name, out):
    """Linear layers in order: W (n_out x n_in, row by row), then b; float32."""
    layers, values = [], []
    for key in sorted({k.rsplit(".", 1)[0] for k in state}, key=lambda k: int(k.split(".")[-1])):
        w, b = state[key + ".weight"].numpy(), state[key + ".bias"].numpy()
        layers.append([w.shape[1], w.shape[0]])
        values += [w.ravel(), b]
    data = np.concatenate(values).astype("<f4")
    (out / f"{name}.bin").write_bytes(data.tobytes())
    (out / f"{name}.json").write_text(json.dumps({"layers": layers}))
    print(f"  {name}: layers {layers}, {data.size} numbers, {data.nbytes / 1024:.0f} KB")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", default="goals_smooth4", help="which trained goal brain (folder in runs/)")
    parser.add_argument("--out", default="hardware/brain")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    env, goals, act = load_goal_brain(f"runs/{args.run}")
    actor = torch.load(f"runs/{args.run}/brain.pt", weights_only=False)["actor"]
    actor = {k.removeprefix("net."): v for k, v in actor.items()}
    bump_config = json.loads(Path("runs/bump/config.json").read_text())
    bump_state = torch.load("runs/bump/detector.pt")
    print("Exporting:")
    export(actor, "actor", out)
    export({k.removeprefix("net."): v for k, v in bump_state.items()}, "bump", out)

    # A few real inputs (from driving around in the simulation) and the answers.
    detector = BumpDetector(bump_config["obs_dim"])
    detector.load_state_dict(bump_state)
    frame = len(env.unwrapped.obs_names)
    rng = np.random.default_rng(0)
    obs, _ = env.reset(seed=0)
    history, checks = [], []
    for t in range(300):
        if t % 100 == 0:
            _, target, mask = sample_goal(rng)
        brain_in = SensorGoals.brain_input(obs, target, mask)
        action = act(obs, target, mask)
        obs, *_ = env.step(action)
        history = (history + [obs[-frame:]])[-bump_config["history"]:]
        if t % 60 == 59:
            bump_in = np.concatenate(history).astype(np.float32)
            checks.append({
                "actor_in": brain_in.tolist(), "drive": action.tolist(),
                "bump_in": bump_in.tolist(),
                "bump": float(detector.probability(bump_in[None])[0])})
    (out / "check.json").write_text(json.dumps(checks))
    print(f"  check.json: {len(checks)} test inputs with PyTorch's answers")


if __name__ == "__main__":
    main()
