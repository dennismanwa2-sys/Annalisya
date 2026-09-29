"""Curiosity-driven exploration through the curriculum of worlds (Phases 4-5A).

No goal, no task: just a world model, and a reward for doing things the world
model can't yet predict. When things stop getting less surprising, the next
world unlocks.

Run from the sim2real folder:
    python -m scripts.train_curious                       # curiosity (disagreement)
    python -m scripts.train_curious --reward none         # control: no curiosity
    python -m scripts.train_curious --reward random       # baseline: random actions
    python -m scripts.train_curious --max-stage 1         # flat floor only (Phase 4)
    python -m scripts.train_curious --resume              # continue a run

Saves to runs/curriculum_<reward>/: brain.pt (checkpoint) and progress.csv.
"""

import argparse
import csv
import time
from pathlib import Path

import numpy as np
import torch

from brain.sac import SAC, ReplayBuffer
from brain.world_model import WorldModelEnsemble
from envs.curriculum import Curriculum
from envs.robot_env import make_ball_env

LEARNING_STARTS = 5_000  # random actions first, so the world model has data
BATCH = 256
LOG_EVERY = 5_000
SAVE_EVERY = 25_000
# A stage unlocks the next one when recent surprise has leveled off (the last
# 15k steps within +/-10% of the 15k before) -- but never before MIN or after MAX.
MIN_STAGE_STEPS, MAX_STAGE_STEPS = 40_000, 80_000

# For measuring exploration only (never seen by the brain): which combinations of
# body states it has experienced, on a 20x20x20x20 grid.
COVERAGE = {"drive_speed": (-15, 15), "gyro_z": (-5, 5), "gravity_x": (-1, 1),
            "distance": (0, 1.2)}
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
    parser.add_argument("--reward", choices=["disagreement", "error", "none", "random"],
                        default="disagreement")
    parser.add_argument("--steps", type=int, default=320_000)
    parser.add_argument("--max-stage", type=int, default=4)
    parser.add_argument("--jerk", type=float, default=0.05,
                        help="penalty per unit of squared change in motor commands")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    run_dir = Path("runs") / f"curriculum_{args.reward}"
    run_dir.mkdir(parents=True, exist_ok=True)

    env = Curriculum(lambda stage: make_ball_env(stage=stage), args.max_stage)
    obs_dim, act_dim = env.observation_space.shape[0], env.action_space.shape[0]
    n_sensors = len(env.body.channels)  # the world model predicts these (not last_action)
    sac = SAC(obs_dim, act_dim)
    world_model = WorldModelEnsemble(obs_dim, act_dim, n_sensors)
    buffer = ReplayBuffer(obs_dim, act_dim, capacity=args.steps)
    coverage = Coverage(env.obs_names)
    reward_scale = 1.0  # running average of raw curiosity, used to normalize it
    step, stage_start, surprise_history = 0, 0, []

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
        env.unlocked, stage_start = ckpt["unlocked"], ckpt["stage_start"]
        surprise_history = ckpt["surprise_history"]
        # The log may have rows from after the last checkpoint: drop them.
        with open(run_dir / "progress.csv", newline="") as f:
            rows = list(csv.reader(f))
        with open(run_dir / "progress.csv", "w", newline="") as f:
            csv.writer(f).writerows([rows[0]] + [r for r in rows[1:] if int(r[0]) <= step])
        print(f"Resumed at step {step:,}, stage {env.unlocked}")

    def reward_fn(obs, act, next_obs):
        nonlocal reward_scale
        # Jerk penalty: squared change from the previous command (the last
        # act_dim numbers of obs). Tames the motor-slamming "whirl" trick.
        jerk = args.jerk * ((act - obs[:, -act_dim:]) ** 2).sum(-1)
        if args.reward == "none":
            return -jerk
        if args.reward == "disagreement":
            raw = world_model.disagreement(obs, act)
        else:
            raw = world_model.prediction_error(obs, act, next_obs[:, :n_sensors])
        # Divide by the running average so the reward stays around 1 even as
        # everything becomes more predictable. Relative novelty is what counts.
        reward_scale = 0.99 * reward_scale + 0.01 * raw.mean().item()
        return raw / (reward_scale + 1e-8) - jerk

    def recent_surprise():
        """Ensemble disagreement on the last LOG_EVERY things the robot did."""
        i = slice(max(0, buffer.size - LOG_EVERY), buffer.size)
        o, a = torch.as_tensor(buffer.obs[i]), torch.as_tensor(buffer.act[i])
        return world_model.disagreement(o, a).mean().item()

    log_file = open(run_dir / "progress.csv", "a", newline="")
    log = csv.writer(log_file)
    if not args.resume:
        log.writerow(["step", "stage", "coverage_cells", "world_model_loss",
                      "recent_surprise", "jerk", "distance_per_episode"])
    obs, info = env.reset(seed=args.seed)
    start_pos, distances = info["privileged"]["position"][:2], []
    wm_loss = 0.0
    t0, s0 = time.time(), step

    while step < args.steps:
        if step < LEARNING_STARTS or args.reward == "random":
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
            if args.reward != "random":
                o, a, n = buffer.sample(BATCH)
                sac.update(o, a, reward_fn(o, a, n), n)

        if step % LOG_EVERY == 0:
            surprise = recent_surprise()
            surprise_history.append(surprise)
            recent = slice(buffer.size - LOG_EVERY, buffer.size)
            jerk = np.abs(buffer.act[recent] - buffer.obs[recent, -act_dim:]).sum(-1).mean()
            fps = (step - s0) / (time.time() - t0)
            dist = np.mean(distances[-10:]) if distances else 0.0
            print(f"step {step:>7,} | stage {env.unlocked} | {fps:4.0f} steps/s | "
                  f"body states {len(coverage.cells):6,} | surprise {surprise:.5f} | "
                  f"jerk {jerk:.2f} | distance/episode {dist:4.1f} m")
            log.writerow([step, env.unlocked, len(coverage.cells), wm_loss, surprise,
                          jerk, dist])
            log_file.flush()

            # Has this world stopped getting less surprising? Then unlock the next.
            in_stage = step - stage_start
            h = surprise_history
            leveled_off = (len(h) >= 6 and
                           0.9 <= np.mean(h[-3:]) / (np.mean(h[-6:-3]) + 1e-12) <= 1.1)
            if ((in_stage >= MIN_STAGE_STEPS and leveled_off) or in_stage >= MAX_STAGE_STEPS):
                if env.unlock_next():
                    stage_start, surprise_history = step, []

        if step % SAVE_EVERY == 0 or step == args.steps:
            torch.save({
                "actor": sac.actor.state_dict(), "critics": sac.critics.state_dict(),
                "target_critics": sac.target_critics.state_dict(),
                "log_alpha": sac.log_alpha.data, "world_model": world_model.state_dict(),
                "buffer": buffer.__dict__, "coverage": coverage.cells,
                "reward_scale": reward_scale, "step": step, "unlocked": env.unlocked,
                "stage_start": stage_start, "surprise_history": surprise_history,
            }, run_dir / "brain.pt")

    print(f"Saved {run_dir / 'brain.pt'}")


if __name__ == "__main__":
    main()
