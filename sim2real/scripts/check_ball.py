"""Headless sanity checks for the pendulum ball (no window needed).

Run from the sim2real folder:
    python -m scripts.check_ball
"""

import math
import time

import mujoco
import numpy as np

from bodies.pendulum_ball import ACTUATORS, SHELL_BODY, PendulumBall
from worlds.stages import StageWorld


def heading_deg(model, data):
    """Direction the robot faces, from the axle direction (fixed in the shell)."""
    axle = data.xmat[model.body(SHELL_BODY).id].reshape(3, 3)[:, 1]
    forward = np.cross(axle, [0, 0, 1])
    return math.degrees(math.atan2(forward[1], forward[0]))


def run(model, data, seconds, drive, steer):
    """Hold a command for some seconds; return the total heading change in degrees."""
    data.ctrl[model.actuator(ACTUATORS[0]).id] = drive
    data.ctrl[model.actuator(ACTUATORS[1]).id] = steer
    turned, last = 0.0, heading_deg(model, data)
    for _ in range(int(seconds / model.opt.timestep)):
        mujoco.mj_step(model, data)
        now = heading_deg(model, data)
        turned += (now - last + 180) % 360 - 180  # handle the -180/+180 wrap-around
        last = now
    return turned


def main():
    model = StageWorld(1).build(PendulumBall())
    data = mujoco.MjData(model)
    shell = model.body(SHELL_BODY).id
    bob = model.body("pendulum").id

    def pendulum_pitch_deg():
        """How far the pendulum hangs forward (+) or back (-) of straight down."""
        offset = data.xipos[bob] - data.xpos[shell]
        axle = data.xmat[shell].reshape(3, 3)[:, 1]
        forward = np.cross(axle, [0, 0, 1])
        return math.degrees(math.atan2(offset @ forward, -offset[2]))

    def pos():
        return data.xpos[shell][:2].copy()

    def speed():
        return np.linalg.norm(data.sensor("true_velocity").data[:2])

    # 1. Sitting still: nothing should move.
    run(model, data, 2.0, drive=0.0, steer=0.0)
    print(f"1. At rest for 2 s:        drift {np.linalg.norm(pos()) * 100:.2f} cm "
          f"(should be ~0)")

    # 2. Drive forward (+x) in a straight line.
    start = pos()
    turned = run(model, data, 3.0, drive=0.5, steer=0.0)
    moved = pos() - start
    print(f"2. Half drive for 3 s:     moved {moved[0]:+.2f} m forward, "
          f"{moved[1]:+.2f} m sideways, speed {speed():.2f} m/s, "
          f"turned {turned:+.1f} deg")

    # 3. Keep driving and steer right: heading should decrease (clockwise).
    turned = run(model, data, 3.0, drive=0.5, steer=0.5)
    print(f"3. Drive + half steer right 3 s: turned {turned:+.0f} deg "
          f"(negative = right)")
    turned = run(model, data, 3.0, drive=0.5, steer=-0.5)
    print(f"   Drive + half steer left 3 s:  turned {turned:+.0f} deg "
          f"(positive = left)")

    # 4. Let go of everything: the ball coasts and the pendulum swings, then settles.
    biggest = 0.0
    for _ in range(int(2.0 / model.opt.timestep)):
        run(model, data, model.opt.timestep, drive=0.0, steer=0.0)
        biggest = max(biggest, abs(pendulum_pitch_deg()))
    print(f"4. Let go for 2 s:         pendulum swung up to {biggest:.0f} deg, "
          f"speed now {speed():.2f} m/s")

    # 5. Full-power burst: how fast can it go?
    run(model, data, 4.0, drive=1.0, steer=0.0)
    print(f"5. Full drive for 4 s:     speed {speed():.2f} m/s")

    # Speed of the simulator on this computer.
    t, n = time.perf_counter(), 5000
    for _ in range(n):
        mujoco.mj_step(model, data)
    rate = n / (time.perf_counter() - t)
    print(f"\nSimulator speed: {rate:,.0f} steps/s = "
          f"{rate * model.opt.timestep:,.0f}x real time")


if __name__ == "__main__":
    main()
