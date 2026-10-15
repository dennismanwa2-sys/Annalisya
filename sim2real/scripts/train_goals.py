"""Phase 6: learn to reach goals stated in the robot's own senses.

Run from the sim2real folder:
    python -m scripts.train_goals                     # Brain G: goals only
    python -m scripts.train_goals --curiosity 0.2     # Brain GC: goals + curiosity bonus
    python -m scripts.train_goals --steps 20000       # quick smoke test
    python -m scripts.train_goals --resume            # continue (same options!)
    python -m scripts.train_goals --no-laser --smooth 2 --name goals_smooth2
                                                      # + penalty on jittery commands

Every 8 s the ball gets a new practice goal ("roll at 4 rad/s", "turn left",
"stop 30 cm from what's in front", ...). Hindsight relabeling turns misses into
lessons; the optional curiosity bonus keeps it exploring.

Saves to runs/goals[_curious]/: brain.pt, config.json and progress.csv.
"""

import argparse
import csv
import json
import time
from collections import defaultdict, deque
from pathlib import Path

import numpy as np
import torch

from brain.her import GoalReplayBuffer
from brain.sac import SAC
from brain.world_model import WorldModelEnsemble
from tasks.sensor_goals import (FEATURES, GOAL_SECONDS, GOAL_TYPES, SensorGoals,
                                make_goal_env, sample_goal)

LEARNING_STARTS = 5_000
BATCH = 256
LOG_EVERY = 10_000
SAVE_EVERY = 25_000


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=400_000)
    parser.add_argument("--curiosity", type=float, default=0.0,
                        help="weight of the curiosity bonus (0 = goals only)")
    parser.add_argument("--stage", type=int, default=3)
    parser.add_argument("--memory", type=int, default=4)
    parser.add_argument("--no-randomize", action="store_true")
    parser.add_argument("--no-laser", action="store_true",
                        help="ball without the distance sensor (the real shell blocks it)")
    parser.add_argument("--smooth", type=float, default=0.0,
                        help="penalty on changing the motor/steer command from one step to the next "
                             "(the real motor buzzes when it jitters)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--name", help="run folder name (default: goals or goals_curious)")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    run_dir = Path("runs") / (args.name or ("goals_curious" if args.curiosity > 0 else "goals"))
    run_dir.mkdir(parents=True, exist_ok=True)
    config = {"stage": args.stage, "memory": args.memory, "laser": not args.no_laser,
              "randomize": not args.no_randomize, "curiosity": args.curiosity, "smooth": args.smooth}
    (run_dir / "config.json").write_text(json.dumps(config))

    env, goals = make_goal_env(args.stage, args.memory, config["randomize"], config["laser"])
    obs_dim, act_dim = env.observation_space.shape[0], env.action_space.shape[0]
    frame = obs_dim // args.memory
    n_sensors = len(env.unwrapped.body.channels)
    sac = SAC(obs_dim + 2 * len(FEATURES), act_dim)  # + goal: targets and mask flags
    world_model = WorldModelEnsemble(obs_dim, act_dim, n_sensors)
    buffer = GoalReplayBuffer(obs_dim, act_dim, args.steps, len(FEATURES))
    reward_scale = 1.0
    step, episode = 0, 0

    if args.resume:
        ckpt = torch.load(run_dir / "brain.pt", weights_only=False)
        sac.actor.load_state_dict(ckpt["actor"])
        sac.critics.load_state_dict(ckpt["critics"])
        sac.target_critics.load_state_dict(ckpt["target_critics"])
        sac.log_alpha.data[:] = ckpt["log_alpha"]
        world_model.load_state_dict(ckpt["world_model"])
        buffer.__dict__.update(ckpt["buffer"])
        reward_scale, step, episode = ckpt["reward_scale"], ckpt["step"], ckpt["episode"]
        with open(run_dir / "progress.csv", newline="") as f:
            rows = list(csv.reader(f))
        with open(run_dir / "progress.csv", "w", newline="") as f:
            csv.writer(f).writerows([rows[0]] + [r for r in rows[1:] if int(r[0]) <= step])
        print(f"Resumed at step {step:,}")

    # The newest frame ends with the last commands actually sent (after the slew
    # limit): comparing them before and after a step gives how much it changed.
    last_cmd = [(args.memory - 1) * frame + env.unwrapped.obs_names.index(f"last_{a}")
                for a in env.unwrapped.body.actuators]

    def next_sensors(next_obs):
        return next_obs[..., (args.memory - 1) * frame:][..., :n_sensors]

    def learn():
        nonlocal reward_scale
        i, target, mask = buffer.sample(BATCH, SensorGoals.hindsight_target)
        reward = SensorGoals.reward(buffer.achieved[i], target, mask)
        o, a, n = buffer.tensors(i)
        if args.smooth > 0:
            change = n.numpy()[:, last_cmd] - o.numpy()[:, last_cmd]
            reward = reward - args.smooth * (change ** 2).sum(-1)
        if args.curiosity > 0:
            raw = world_model.disagreement(o, a)
            reward_scale = 0.99 * reward_scale + 0.01 * raw.mean().item()
            reward = reward + args.curiosity * (raw / (reward_scale + 1e-8)).numpy()
        sac.update(torch.as_tensor(SensorGoals.brain_input(o.numpy(), target, mask)), a,
                   torch.as_tensor(reward, dtype=torch.float32),
                   torch.as_tensor(SensorGoals.brain_input(n.numpy(), target, mask)))

    log_file = open(run_dir / "progress.csv", "a", newline="")
    log = csv.writer(log_file)
    if not args.resume:
        log.writerow(["step", "on_target", *GOAL_TYPES])
    # On-target share in the second half of each goal (the first half is for getting there).
    scores = defaultdict(lambda: deque(maxlen=50))
    goal_steps = round(GOAL_SECONDS / 0.02)

    obs, _ = env.reset(seed=args.seed)
    name, target, mask = sample_goal(env.np_random, goals.features(obs))
    t_goal, hits = 0, []
    t0, s0 = time.time(), step

    while step < args.steps:
        if step < LEARNING_STARTS:
            action = env.action_space.sample()
        else:
            action = sac.act(SensorGoals.brain_input(obs, target, mask))
        next_obs, _, _, truncated, _ = env.step(action)
        achieved = goals.features(next_obs)
        buffer.add(obs, action, next_obs, achieved, target, mask, episode)
        if t_goal >= goal_steps // 2:
            hits.append(SensorGoals.on_target(achieved, target, mask))
        obs, step, t_goal = next_obs, step + 1, t_goal + 1

        if truncated or t_goal >= goal_steps:
            scores[name].append(np.mean(hits) if hits else 0.0)
            if truncated:
                obs, _ = env.reset()
                episode += 1
            name, target, mask = sample_goal(env.np_random, goals.features(obs))
            t_goal, hits = 0, []

        if step >= LEARNING_STARTS:
            o, a, n = buffer.tensors(np.random.randint(0, buffer.size,
                                                       (world_model.members, BATCH)))
            world_model.train_step(o, a, next_sensors(n))
            learn()

        if step % LOG_EVERY == 0:
            per_type = [np.mean(scores[t]) if scores[t] else 0.0 for t in GOAL_TYPES]
            overall = np.mean(per_type)
            fps = (step - s0) / (time.time() - t0)
            print(f"step {step:>7,} | {fps:4.0f} steps/s | on target {overall:4.0%} | "
                  + " ".join(f"{t} {s:3.0%}" for t, s in zip(GOAL_TYPES, per_type)))
            log.writerow([step, overall, *per_type])
            log_file.flush()

        if step % SAVE_EVERY == 0 or step == args.steps:
            torch.save({
                "actor": sac.actor.state_dict(), "critics": sac.critics.state_dict(),
                "target_critics": sac.target_critics.state_dict(),
                "log_alpha": sac.log_alpha.data, "world_model": world_model.state_dict(),
                "buffer": buffer.__dict__, "reward_scale": reward_scale,
                "step": step, "episode": episode,
            }, run_dir / "brain.pt")

    print(f"Saved {run_dir / 'brain.pt'}")


if __name__ == "__main__":
    main()
