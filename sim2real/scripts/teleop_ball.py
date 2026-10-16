"""Drive the pendulum ball with the keyboard, through the same environment a brain uses.

Run from the sim2real folder:
    python -m scripts.teleop_ball             # flat floor
    python -m scripts.teleop_ball --stage 4   # walls, objects, ramps, ice, carpet

Keys (click the viewer window first so it has focus):
    Up / Down      drive command +/- 0.1   (forward / backward)
    Left / Right   steer command -/+ 0.2   (left / right)
    Enter          stop: drive and steer back to 0
    Backspace      new episode (random direction, new sensor quirks)

The left panel shows exactly the numbers the brain will receive.
"""

import argparse
import math
import time

import mujoco
import mujoco.viewer
import numpy as np

from envs.robot_env import make_ball_env

# GLFW key codes (what the viewer passes to key_callback)
KEY_UP, KEY_DOWN, KEY_LEFT, KEY_RIGHT = 265, 264, 263, 262
KEY_ENTER, KEY_BACKSPACE = 257, 259

DRIVE_STEP = 0.1
STEER_STEP = 0.2

command = {"drive": 0.0, "steer": 0.0, "reset": False}


def clamp(x):
    return max(-1.0, min(1.0, round(x, 2)))


def on_key(key):
    if key == KEY_UP:
        command["drive"] = clamp(command["drive"] + DRIVE_STEP)
    elif key == KEY_DOWN:
        command["drive"] = clamp(command["drive"] - DRIVE_STEP)
    elif key == KEY_RIGHT:
        command["steer"] = clamp(command["steer"] + STEER_STEP)
    elif key == KEY_LEFT:
        command["steer"] = clamp(command["steer"] - STEER_STEP)
    elif key == KEY_ENTER:
        command["drive"] = command["steer"] = 0.0
    elif key == KEY_BACKSPACE:
        command["reset"] = True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", type=int, default=1, choices=[1, 2, 3, 4])
    args = parser.parse_args()

    env = make_ball_env(stage=args.stage)
    obs, info = env.reset(seed=0)
    control_dt = env.frame_skip * env.model.opt.timestep

    with mujoco.viewer.launch_passive(env.model, env.data, key_callback=on_key) as viewer:
        # Camera follows the ball.
        with viewer.lock():
            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
            viewer.cam.trackbodyid = env.model.body("shell").id
            viewer.cam.distance = 1.2
            viewer.cam.elevation = -25

        next_step = time.time()
        while viewer.is_running():
            if command["reset"]:
                obs, info = env.reset()
                command.update(drive=0.0, steer=0.0, reset=False)

            # Run control steps (20 ms of robot time each) until we've caught up
            # with the real clock, then draw once. (Episodes normally end after
            # 20 s; here we just keep driving.)
            for _ in range(5):  # if drawing is very slow, don't try to catch up forever
                if next_step > time.time():
                    break
                obs, _, _, _, info = env.step([command["drive"], command["steer"]])
                next_step += control_dt
            else:
                next_step = time.time()

            truth = info["privileged"]
            speed = np.linalg.norm(truth["velocity"][:2])
            x, y, _ = truth["position"]
            viewer.set_texts([
                (None, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                 "WHAT THE BRAIN SEES\n" + "\n".join(env.obs_names),
                 "\n" + "\n".join(f"{v:+.2f}" for v in obs)),
                (None, mujoco.mjtGridPos.mjGRID_TOPRIGHT,
                 "SIM-ONLY TRUTH\nspeed\nheading\nposition",
                 f"\n{speed:.2f} m/s\n{math.degrees(truth['heading']):+.0f} deg\n"
                 f"({x:+.2f}, {y:+.2f}) m"),
            ])
            viewer.sync()
            time.sleep(max(0.0, next_step - time.time()))


if __name__ == "__main__":
    main()
