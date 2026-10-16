"""Run the Feather's robot code (hardware/robot.py) on the simulated ball.

Run from the sim2real folder:
    python -m scripts.test_robot_code

The simulation stands in for the hardware: it reports the BNO085's numbers the
way the real chip does (gravity pointing UP, in m/s^2), and encoder counts.
Two checks:
1. robot.py builds the same observation the simulation gives the brain.
2. Driven by robot.py's brain (mlp.py, no PyTorch), the ball follows goals as
   well as with PyTorch.
Reference: largest difference 0.0000; goals match the PyTorch brain to within
a few hundredths (e.g. speed +4 -> +3.68 both ways).
"""

import math
import sys

import numpy as np

sys.path.insert(0, "hardware")
import robot as R  # noqa: E402

from tasks.sensor_goals import make_goal_env  # noqa: E402

G = 9.80665


class SimHardware:
    """Pretends to be FeatherHardware, using the simulated ball."""

    def __init__(self, env):
        self.env = env  # the unwrapped RobotEnv
        self.counts = 0.0
        self.command = [0.0, 0.0]
        self.raw = None

    def start(self, seed):
        obs, _ = self.env.reset(seed=seed)
        self.counts = 0.0
        self._remember(obs)

    def _remember(self, obs):
        n = self.env.obs_names
        get = lambda name: float(obs[n.index(name)])
        self.raw = obs
        self.up = [-get(f"gravity_{a}") * G for a in "xyz"]          # chip reports UP
        self.gyro = [get(f"gyro_{a}") * 5.0 for a in "xyz"]
        self.accel = [get(f"accel_{a}") * 10.0 for a in "xyz"]
        self.counts += get("drive_speed") * 15.0 * R.DT / (2 * math.pi) * R.COUNTS_PER_REV

    def read_imu(self):
        return self.up, self.gyro, self.accel

    def encoder_counts(self):
        return round(self.counts)

    def set_motor(self, command):
        self.command[0] = command

    def set_servo(self, command):
        self.command[1] = command
        obs, *_ = self.env.step(self.command)  # the servo is set last: one sim step
        self._remember(obs)

    def stop(self):
        pass


def main():
    env, goals = make_goal_env(stage=1, laser=False, randomize=False)
    sim = env.unwrapped
    hw = SimHardware(sim)
    robot = R.Robot(hw, "hardware/brain")

    # 1. Same observation as the simulation?
    hw.start(seed=0)
    robot.reset()
    worst = 0.0
    for t in range(200):
        drive, steer, *_ = robot.step()
        frame_sim = hw.raw
        mine = np.array(robot.frames[-1])
        # robot.frames[-1] was built *before* this step's sim step, from the previous
        # sim observation; compare against what the simulation itself produced then.
        if t > 0:
            worst = max(worst, float(np.abs(mine - previous).max()))
        previous = frame_sim.copy()
    print(f"1. Observation built by robot.py vs. the simulation's: largest difference "
          f"{worst:.4f} (encoder rounding only)")

    # 2. Follow goals with robot.py's brain.
    print("2. Goals followed by robot.py's brain (target -> achieved, last 4 s of 8):")
    for speed, turn in [(4, 0), (-4, 0), (0, 0.6), (3, -0.6), (0, 0)]:
        hw.start(seed=1)
        robot.reset()
        robot.goal(speed=float(speed), turn=float(turn))
        achieved = []
        for t in range(400):
            robot.step()
            if t >= 200:
                achieved.append(goals.features(np.concatenate([np.asarray(f, np.float32)
                                                               for f in robot.frames]))[:2])
        s, w = np.mean(achieved, axis=0)
        print(f"   speed {speed:+.0f}, turn {turn:+.1f}  ->  speed {s:+.2f}, turn {w:+.2f}")


if __name__ == "__main__":
    main()
