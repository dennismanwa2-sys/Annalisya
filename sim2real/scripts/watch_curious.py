"""Watch a curiosity-trained ball play, with a live "surprise" meter.

Run from the sim2real folder (after training):
    python -m scripts.watch_curious                  # curious brain, in stage 4
    python -m scripts.watch_curious --stage 3        # ...in the objects world
    python -m scripts.watch_curious --run none       # compare: the no-curiosity brain

Surprise = how much the world model's ensemble members disagree about what
happens next. High = the robot is doing something it doesn't understand yet.
Backspace = new episode.
"""

import argparse
import time

import mujoco
import mujoco.viewer
import numpy as np
import torch

from brain.sac import Actor
from brain.world_model import WorldModelEnsemble
from envs.robot_env import make_ball_env

KEY_BACKSPACE = 259
restart = {"now": False}


def on_key(key):
    if key == KEY_BACKSPACE:
        restart["now"] = True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", default="disagreement")
    parser.add_argument("--stage", type=int, default=4, choices=[1, 2, 3, 4])
    args = parser.parse_args()

    env = make_ball_env(stage=args.stage)
    obs_dim, act_dim = env.observation_space.shape[0], env.action_space.shape[0]
    ckpt = torch.load(f"runs/curriculum_{args.run}/brain.pt", weights_only=False)
    actor = Actor(obs_dim, act_dim)
    actor.load_state_dict(ckpt["actor"])
    world_model = WorldModelEnsemble(obs_dim, act_dim, len(env.body.channels))
    world_model.load_state_dict(ckpt["world_model"])

    control_dt = env.frame_skip * env.model.opt.timestep
    obs, info = env.reset(seed=0)
    surprise = 0.0

    with mujoco.viewer.launch_passive(env.model, env.data, key_callback=on_key) as viewer:
        with viewer.lock():
            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
            viewer.cam.trackbodyid = env.model.body("shell").id
            viewer.cam.distance = 1.5
            viewer.cam.elevation = -30

        next_step = time.time()
        while viewer.is_running():
            for _ in range(5):  # catch up with the real clock, then draw once
                if next_step > time.time():
                    break
                with torch.no_grad():
                    o = torch.as_tensor(obs)[None]
                    action = actor(o)[0]
                    raw = world_model.disagreement(o, action).item()
                surprise = 0.9 * surprise + 0.1 * raw  # smoothed for display
                obs, _, _, truncated, info = env.step(action[0].numpy())
                next_step += control_dt
                if truncated or restart["now"]:
                    obs, info = env.reset()
                    restart["now"] = False
            else:
                next_step = time.time()

            speed = np.linalg.norm(info["privileged"]["velocity"][:2])
            bar = "#" * min(40, int(surprise * 400))
            distance = obs[env.obs_names.index("distance")] * env.body.p.range_max
            viewer.set_texts((None, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                              "surprise\n\nspeed\nlaser\ndrive\nsteer",
                              f"{surprise:.4f}\n{bar}\n{speed:.2f} m/s\n{distance:.2f} m\n"
                              f"{obs[-2]:+.2f}\n{obs[-1]:+.2f}"))
            viewer.sync()
            time.sleep(max(0.0, next_step - time.time()))


if __name__ == "__main__":
    main()
