"""Phase 4: curiosity-driven exploration. No goal, no task: just a world model,
and a reward for doing things the world model can't yet predict.

Run from the sim2real folder:
    python -m scripts.train_curious                       # curiosity (disagreement)
    python -m scripts.train_curious --reward none         # control: no curiosity at all
    python -m scripts.train_curious --reward error        # naive curiosity (noisy-TV prone)
    python -m scripts.train_curious --resume              # continue a run

Saves to runs/curious_<reward>/: brain.pt (checkpoint) and progress.csv.
"""

import argparse
import csv
import time
from pathlib import Path

import numpy as np
import torch

from brain.sac import SAC, ReplayBuffer
from brain.world_model import WorldModelEnsemble
from envs.robot_env import make_ball_env

LEARNING_STARTS = 5_000  # random actions first, so the world model has data
BATCH = 256
LOG_EVERY = 5_000
SAVE_EVERY = 25_000

# For measuring exploration only (never seen by the brain): which combinations of
# body states it has experienced, on a 20x20x20 grid.
COVERAGE = {"drive_speed": (-15, 15), "gyro_z": (-5, 5), "gravity_x": (-1, 1)}
BINS = 20


class Coverage:
    def __init__(self, obs_names):
        self.index = [obs_names.index(name) for name in COVERAGE]
        self.low = np.array([lo for lo, _ in COVERAGE.values()])
        self.high = np.array([hi for _, hi in COVERAGE.values()])
        self.cells = set()

    def add(self, clean_sensors):
        x = (clean_sensors[self.index] - self.low) / (self.high - self.low)
        self.cells.add(tuple(np.clip((x * BINS).astype(int), 0, BINS - 1)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reward", choices=["disagreement", "error", "none"],
                        default="disagreement")
    parser.add_argument("--steps", type=int, default=200_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    run_dir = Path("runs") / f"curious_{args.reward}"
    run_dir.mkdir(parents=True, exist_ok=True)

    env = make_ball_env()
    obs_dim, act_dim = env.observation_space.shape[0], env.action_space.shape[0]
    n_sensors = len(env.body.channels)  # the world model predicts these (not last_action)
    sac = SAC(obs_dim, act_dim)
    world_model = WorldModelEnsemble(obs_dim, act_dim, n_sensors)
    buffer = ReplayBuffer(obs_dim, act_dim, capacity=args.steps)
    coverage = Coverage(env.obs_names)
    reward_scale = 1.0  # running average of raw curiosity, used to normalize it
    step = 0

    if args.resume:
        ckpt = torch.load(run_dir / "brain.pt", weights_only=False)
        sac.actor.load_state_dict(ckpt["actor"])
        sac.critics.load_state_dict(ckpt["critics"])
        sac.target_critics.load_state_dict(ckpt["target_critics"])
        sac.log_alpha.data[:] = ckpt["log_alpha"]
        world_model.load_state_dict(ckpt["world_model"])
        buffer.__dict__.update(ckpt["buffer"])
        coverage.cells = ckpt["coverage"]
        reward_scale, step = ckpt["reward_scale"], ckpt["step"]
        print(f"Resumed at step {step:,}")

    def curiosity(obs, act, next_obs):
        nonlocal reward_scale
        if args.reward == "none":
            return torch.zeros(len(obs)), 0.0
        if args.reward == "disagreement":
            raw = world_model.disagreement(obs, act)
        else:
            raw = world_model.prediction_error(obs, act, next_obs[:, :n_sensors])
        # Divide by the running average so the reward stays around 1 even as
        # everything becomes more predictable. Relative novelty is what counts.
        reward_scale = 0.99 * reward_scale + 0.01 * raw.mean().item()
        return raw / (reward_scale + 1e-8), raw.mean().item()

    log_file = open(run_dir / "progress.csv", "a", newline="")
    log = csv.writer(log_file)
    if not args.resume:
        log.writerow(["step", "coverage_cells", "world_model_loss", "raw_curiosity",
                      "alpha", "distance_per_episode"])
    obs, info = env.reset(seed=args.seed)
    start_pos, distances = info["privileged"]["position"][:2], []
    wm_loss = raw = 0.0
    t0, s0 = time.time(), step

    while step < args.steps:
        if step < LEARNING_STARTS:
            action = env.action_space.sample()
        else:
            action = sac.act(obs)
        next_obs, _, _, truncated, info = env.step(action)
        buffer.add(obs, action, next_obs)
        coverage.add(env.body.read_sensors(env.model, env.data))
        obs = next_obs
        step += 1
        if truncated:
            distances.append(np.linalg.norm(info["privileged"]["position"][:2] - start_pos))
            obs, info = env.reset()
            start_pos = info["privileged"]["position"][:2]

        if step >= LEARNING_STARTS:
            # 1. World model: get better at predicting (each member its own batch).
            o, a, n = buffer.sample(world_model.members, BATCH)
            wm_loss = world_model.train_step(o, a, n[..., :n_sensors])
            # 2. Brain: learn to seek out what the world model can't predict yet.
            o, a, n = buffer.sample(BATCH)
            reward, raw = curiosity(o, a, n)
            sac.update(o, a, reward, n)

        if step % LOG_EVERY == 0:
            fps = (step - s0) / (time.time() - t0)
            dist = np.mean(distances[-10:]) if distances else 0.0
            alpha = sac.log_alpha.exp().item()
            print(f"step {step:>7,} | {fps:4.0f} steps/s | body states explored "
                  f"{len(coverage.cells):5,} | world model error {wm_loss:.4f} | "
                  f"curiosity {raw:.5f} | distance/episode {dist:4.1f} m")
            log.writerow([step, len(coverage.cells), wm_loss, raw, alpha, dist])
            log_file.flush()

        if step % SAVE_EVERY == 0 or step == args.steps:
            torch.save({
                "actor": sac.actor.state_dict(), "critics": sac.critics.state_dict(),
                "target_critics": sac.target_critics.state_dict(),
                "log_alpha": sac.log_alpha.data, "world_model": world_model.state_dict(),
                "buffer": buffer.__dict__, "coverage": coverage.cells,
                "reward_scale": reward_scale, "step": step,
            }, run_dir / "brain.pt")

    print(f"Saved {run_dir / 'brain.pt'}")


if __name__ == "__main__":
    main()
