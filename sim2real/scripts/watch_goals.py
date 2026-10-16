"""Give a goal brain orders with the keyboard and watch it carry them out.

Run from the sim2real folder (after training):
    python -m scripts.watch_goals                      # Brain G
    python -m scripts.watch_goals --run goals_curious  # Brain GC

Keys (click the viewer first):
    Up / Down      speed goal +/- 1 rad/s
    Left / Right   turn goal left / right (0.3 rad/s steps)
    A              approach: stop 30 cm from whatever is ahead (point it at
                   something first, e.g. roll toward a wall)
    S              stay still
    Enter          auto: a random practice goal every 8 s
    Backspace      new episode

The panel shows the goal next to what the sensors measure, and whether
the ball is on target right now.
"""

import argparse
import time

import mujoco
import mujoco.viewer
import numpy as np

from tasks.sensor_goals import GOAL_SECONDS, SensorGoals, load_goal_brain, sample_goal

KEY_UP, KEY_DOWN, KEY_LEFT, KEY_RIGHT = 265, 264, 263, 262
KEY_ENTER, KEY_BACKSPACE, KEY_A, KEY_S = 257, 259, 65, 83

goal = {"target": np.zeros(4, np.float32), "mask": np.array([1, 1, 0, 0], np.float32),
        "auto": True, "reset": False}


def on_key(key):
    t, m = goal["target"], goal["mask"]
    if key in (KEY_UP, KEY_DOWN, KEY_LEFT, KEY_RIGHT, KEY_A, KEY_S):
        goal["auto"] = False
    if key in (KEY_UP, KEY_DOWN):
        if m[2]:  # leaving an approach goal
            t[:], m[:] = 0, 0
        t[0] = np.clip(t[0] + (1 if key == KEY_UP else -1), -8, 8)
        m[0] = 1
    elif key in (KEY_LEFT, KEY_RIGHT):
        if m[2]:
            t[:], m[:] = 0, 0
        t[1] = np.clip(round(t[1] + (0.3 if key == KEY_LEFT else -0.3), 1), -1.2, 1.2)
        m[1] = 1
    elif key == KEY_A:
        t[:], m[:] = (0, 0, 0.3, 0), (1, 0, 1, 1)
    elif key == KEY_S:
        t[:], m[:] = 0, (1, 1, 0, 0)
    elif key == KEY_ENTER:
        goal["auto"] = True
    elif key == KEY_BACKSPACE:
        goal["reset"] = True


def describe(target, mask):
    parts = []
    if mask[0] and not mask[2]:
        parts.append(f"roll {target[0]:+.0f} rad/s")
    if mask[1]:
        parts.append("turn " + ("straight" if abs(target[1]) < 0.05 else
                                f"{'left' if target[1] > 0 else 'right'} {abs(target[1]):.1f}"))
    if mask[2]:
        parts.append(f"stop {target[2] * 100:.0f} cm from what's ahead")
    return ", ".join(parts) or "nothing"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", default="goals")
    parser.add_argument("--stage", type=int, help="override the training world")
    args = parser.parse_args()

    overrides = {"stage": args.stage} if args.stage else {}
    env, goals, act = load_goal_brain(f"runs/{args.run}", **overrides)
    robot = env.unwrapped
    control_dt = robot.frame_skip * robot.model.opt.timestep
    obs, _ = env.reset(seed=0)
    t_goal = 0

    with mujoco.viewer.launch_passive(robot.model, robot.data, key_callback=on_key) as viewer:
        with viewer.lock():
            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
            viewer.cam.trackbodyid = robot.model.body("shell").id
            viewer.cam.distance = 1.8
            viewer.cam.elevation = -35

        next_step = time.time()
        while viewer.is_running():
            for _ in range(5):  # catch up with the real clock, then draw once
                if next_step > time.time():
                    break
                if goal["auto"] and t_goal % round(GOAL_SECONDS / control_dt) == 0:
                    _, goal["target"][:], goal["mask"][:] = sample_goal(
                        robot.np_random, goals.features(obs))
                obs, _, _, truncated, _ = env.step(act(obs, goal["target"], goal["mask"]))
                next_step += control_dt
                t_goal += 1
                if truncated or goal["reset"]:
                    obs, _ = env.reset()
                    goal["reset"], t_goal = False, 0
            else:
                next_step = time.time()

            f = goals.features(obs)
            hit = SensorGoals.on_target(f, goal["target"], goal["mask"])
            viewer.set_texts((None, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                              "goal\n\nspeed\nturn\nahead\ntilt\n\non target",
                              f"{'(auto) ' if goal['auto'] else ''}"
                              f"{describe(goal['target'], goal['mask'])}\n\n"
                              f"{f[0]:+.1f} rad/s\n{f[1]:+.2f} rad/s\n{f[2]:.2f} m\n"
                              f"{np.degrees(f[3]):+.0f} deg\n\n"
                              f"{'YES' if hit else 'no'}"))
            viewer.sync()
            time.sleep(max(0.0, next_step - time.time()))


if __name__ == "__main__":
    main()
