"""Watch the trained brain drive to targets in the viewer.

Run from the sim2real folder (after training):
    python -m scripts.watch_go_to
    python -m scripts.watch_go_to --model runs/go_to/checkpoints/sac_50000_steps.zip

The red disc is the target. Backspace = new target now.
"""

import argparse
import time

import mujoco
import mujoco.viewer
import numpy as np
from stable_baselines3 import SAC

from tasks.go_to import env_for_brain

KEY_BACKSPACE = 259
new_target = {"now": False}


def on_key(key):
    if key == KEY_BACKSPACE:
        new_target["now"] = True


def draw_target(viewer, env):
    x, y = env.get_wrapper_attr("target")
    with viewer.lock():
        mujoco.mjv_initGeom(
            viewer.user_scn.geoms[0], type=mujoco.mjtGeom.mjGEOM_CYLINDER,
            size=[env.get_wrapper_attr("reach_radius"), 0.002, 0], pos=[x, y, 0.002],
            mat=np.eye(3).flatten(), rgba=[1, 0.2, 0.2, 0.6])
        viewer.user_scn.ngeom = 1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="runs/go_to/model.zip")
    args = parser.parse_args()

    env = env_for_brain(args.model)
    robot = env.unwrapped
    model = SAC.load(args.model, device="cpu")
    control_dt = robot.frame_skip * robot.model.opt.timestep
    obs, info = env.reset(seed=0)
    reached = tried = 0

    with mujoco.viewer.launch_passive(robot.model, robot.data, key_callback=on_key) as viewer:
        with viewer.lock():
            viewer.cam.lookat[:] = [0, 0, 0]
            viewer.cam.distance = 7
            viewer.cam.elevation = -60
        draw_target(viewer, env)

        next_step = time.time()
        while viewer.is_running():
            for _ in range(5):  # catch up with the real clock, then draw once
                if next_step > time.time():
                    break
                action, _ = model.predict(obs, deterministic=True)
                obs, _, terminated, truncated, info = env.step(action)
                next_step += control_dt
                if terminated or truncated or new_target["now"]:
                    tried += 1
                    reached += bool(info["is_success"])
                    obs, info = env.reset()
                    new_target["now"] = False
                    draw_target(viewer, env)
            else:
                next_step = time.time()

            viewer.set_texts((None, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                              "distance\nreached",
                              f"{env.get_wrapper_attr('last_distance'):.2f} m\n{reached} / {tried}"))
            viewer.sync()
            time.sleep(max(0.0, next_step - time.time()))


if __name__ == "__main__":
    main()
