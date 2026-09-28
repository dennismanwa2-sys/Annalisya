"""Phase 3: teach the ball to roll to a target, with SAC (Stable-Baselines3).

Run from the sim2real folder:
    python -m scripts.train_go_to                  # 150k steps, ~20-40 min on a laptop
    python -m scripts.train_go_to --steps 20000    # quick smoke test
    python -m scripts.train_go_to --resume         # continue from the last checkpoint

Saves to runs/go_to/: model.zip (the brain), checkpoints/, and progress.csv.
"""

import argparse
from pathlib import Path

import torch
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.logger import configure

from tasks.go_to import make_go_to_env

RUN_DIR = Path("runs") / "go_to"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=150_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    torch.set_num_threads(2)  # tiny networks: more threads just adds overhead
    env = make_go_to_env()
    checkpoints = RUN_DIR / "checkpoints"

    if args.resume:
        latest = max(checkpoints.glob("sac_*_steps.zip"), key=lambda p: p.stat().st_mtime)
        print(f"Resuming from {latest}")
        model = SAC.load(latest, env=env, device="cpu")
        model.load_replay_buffer(str(latest).replace("sac_", "sac_replay_buffer_")
                                 .replace(".zip", ".pkl"))
    else:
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
    model.set_logger(configure(str(RUN_DIR), ["stdout", "csv"]))

    model.learn(
        total_timesteps=args.steps,
        callback=CheckpointCallback(25_000, str(checkpoints), name_prefix="sac",
                                    save_replay_buffer=True),
        log_interval=10,  # print a progress table every 10 episodes
        reset_num_timesteps=not args.resume,
    )
    model.save(RUN_DIR / "model")
    print(f"Saved {RUN_DIR / 'model.zip'}")


if __name__ == "__main__":
    main()
