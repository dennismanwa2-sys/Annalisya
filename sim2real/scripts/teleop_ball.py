"""Drive the pendulum ball with the keyboard in the MuJoCo viewer.

Run from the sim2real folder:
    python -m scripts.teleop_ball

Keys (click the viewer window first so it has focus):
    Up / Down      drive command +/- 0.1   (forward / backward)
    Left / Right   steer command -/+ 0.2   (left / right)
    Enter          stop: drive and steer back to 0
    Backspace      reset the ball to the start
"""

import math
import time

import mujoco
import mujoco.viewer
import numpy as np

from bodies.pendulum_ball import ACTUATORS, SHELL_BODY, build_model

# GLFW key codes (what the viewer passes to key_callback)
KEY_UP, KEY_DOWN, KEY_LEFT, KEY_RIGHT = 265, 264, 263, 262
KEY_ENTER, KEY_BACKSPACE = 257, 259

DRIVE_STEP = 0.1
STEER_STEP = 0.2
FPS = 60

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
    model = build_model()
    data = mujoco.MjData(model)
    shell = model.body(SHELL_BODY).id
    drive_id = model.actuator(ACTUATORS[0]).id
    steer_id = model.actuator(ACTUATORS[1]).id
    # If drawing is slow, never simulate more than this much per frame
    # (otherwise the program falls further and further behind).
    max_steps_per_frame = round(0.1 / model.opt.timestep)

    with mujoco.viewer.launch_passive(model, data, key_callback=on_key) as viewer:
        # Camera follows the ball.
        with viewer.lock():
            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
            viewer.cam.trackbodyid = shell
            viewer.cam.distance = 1.2
            viewer.cam.elevation = -25

        wall_start, sim_start = time.time(), data.time
        while viewer.is_running():
            frame_start = time.time()

            if command["reset"]:
                mujoco.mj_resetData(model, data)
                command.update(drive=0.0, steer=0.0, reset=False)
                wall_start, sim_start = time.time(), data.time

            data.ctrl[drive_id] = command["drive"]
            data.ctrl[steer_id] = command["steer"]

            # Step physics until simulated time catches up with the real clock.
            steps = 0
            while (data.time - sim_start < time.time() - wall_start
                   and steps < max_steps_per_frame):
                mujoco.mj_step(model, data)
                steps += 1
            if steps == max_steps_per_frame:  # too slow to keep up: let it slide
                wall_start, sim_start = time.time(), data.time

            axle = data.xmat[shell].reshape(3, 3)[:, 1]
            forward = np.cross(axle, [0, 0, 1])
            heading = math.degrees(math.atan2(forward[1], forward[0]))
            speed = np.linalg.norm(data.sensor("true_velocity").data[:2])
            x, y, _ = data.sensor("true_position").data
            gyro = data.sensor("imu_gyro").data
            viewer.set_texts((
                None, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                "drive\nsteer\nspeed\nheading\nposition\nIMU gyro",
                f"{command['drive']:+.1f}\n{command['steer']:+.1f}\n"
                f"{speed:.2f} m/s\n{heading:+.0f} deg\n({x:+.2f}, {y:+.2f}) m\n"
                f"{gyro[0]:+.1f} {gyro[1]:+.1f} {gyro[2]:+.1f} rad/s",
            ))
            viewer.sync()

            time.sleep(max(0.0, 1 / FPS - (time.time() - frame_start)))


if __name__ == "__main__":
    main()
