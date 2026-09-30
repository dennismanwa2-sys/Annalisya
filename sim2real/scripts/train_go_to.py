"""Teach the ball to roll to a target, with SAC (Stable-Baselines3). Phases 3 and 5B.

Run from the sim2real folder:
    python -m scripts.train_go_to                           # Brain A: one fixed ball
    python -m scripts.train_go_to --randomize --memory 4    # Brain B: tough brain
    python -m scripts.train_go_to --steps 20000             # quick smoke test
    python -m scripts.train_go_to --resume                  # continue (same options!)

Saves to runs/go_to[_random][_mem4]/: model.zip (the brain), config.json (how it
was trained), checkpoints/, and progress.csv.
"""

import argparse
import json
from pathlib import Path

import torch
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.logger import configure

from tasks.go_to import make_go_to_env


class KeepLatestCheckpoint(CheckpointCallback):
    """Save a checkpoint every so often, but keep only the newest one on disk
    (each replay-buffer file can be 150+ MB)."""

    def _on_step(self) -> bool:
        super()._on_step()
        if self.n_calls % self.save_freq == 0:
            folder = Path(self.save_path)
            steps = lambda p: int(p.stem.split("_")[-2])
            newest = max(steps(p) for p in folder.glob("sac_*_steps.zip"))
            for old in folder.glob("sac_*_steps.*"):
                if steps(old) < newest:
                    old.unlink()
        return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=300_000)
    parser.add_argument("--randomize", action="store_true",
                        help="new random physics every episode (domain randomization)")
    parser.add_argument("--memory", type=int, default=1,
                        help="how many recent observations the brain sees at once")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    torch.set_num_threads(args.threads)  # tiny networks: more threads can add overhead
    name = "go_to" + ("_random" if args.randomize else "") + (
        f"_mem{args.memory}" if args.memory > 1 else "")
    run_dir = Path("runs") / name
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(
        json.dumps({"randomize": args.randomize, "memory": args.memory}))
    env = make_go_to_env(memory=args.memory, randomize=args.randomize)
    checkpoints = run_dir / "checkpoints"

    if args.resume:
        latest = max(checkpoints.glob("sac_*_steps.zip"), key=lambda p: p.stat().st_mtime)
        print(f"Resuming from {latest}")
        model = SAC.load(latest, env=env, device="cpu")
        model.load_replay_buffer(str(latest).replace("sac_", "sac_replay_buffer_")
                                 .replace(".zip", ".pkl"))
        # Keep the log so far: SB3 starts a fresh progress.csv on every run.
        log = run_dir / "progress.csv"
        if log.exists():
            log.rename(run_dir / f"progress_until_{model.num_timesteps}.csv")
    else:
        # A fresh run: checkpoints from an older run in this folder would never be
        # resumed, and would confuse "keep the newest", so remove them.
        for old in checkpoints.glob("sac_*_steps.*"):
            old.unlink()
        model = SAC(
            "MlpPolicy", env,
            policy_kwargs=dict(net_arch=[64, 64]),  # small enough for an ESP32 later
            buffer_size=300_000,     # remembered experience (~100 MB of RAM)
            learning_starts=5_000,   # act randomly at first to collect varied data
            batch_size=256,
            seed=args.seed,
            device="cpu",
            verbose=1,
        )
    model.set_logger(configure(str(run_dir), ["stdout", "csv"]))

    model.learn(
        # When resuming, SB3 counts these steps on top of the ones already done.
        total_timesteps=args.steps - (model.num_timesteps if args.resume else 0),
        callback=KeepLatestCheckpoint(25_000, str(checkpoints), name_prefix="sac",
                                      save_replay_buffer=True),
        log_interval=10,  # print a progress table every 10 episodes
        reset_num_timesteps=not args.resume,
    )
    model.save(run_dir / "model")
    print(f"Saved {run_dir / 'model.zip'}")


if __name__ == "__main__":
    main()
