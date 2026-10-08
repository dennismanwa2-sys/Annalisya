"""Check scripts/compare.py on a fake "real" drive with known physics.

    python -m scripts.test_compare

A simulated ball with a weaker, slower motor and a bigger dead band (the secret)
is driven by the Feather's own code (hardware/robot.py) through a series of
goals, logged in the same format as scripts/remote.py. A fake referee track of
it, with its clock 2.3 s off, is written too. Then scripts/compare.py --fit
--track should find the secret settings and the 2.3 s.
"""

import csv
import math
import subprocess
import sys

import numpy as np

sys.path.insert(0, "hardware")
import robot as R  # noqa: E402

from scripts.compare import FRAME  # noqa: E402
from scripts.test_robot_code import SimHardware  # noqa: E402
from tasks.sensor_goals import make_goal_env  # noqa: E402

SECRET = {"motor_speed": 0.8, "motor_strength": 0.8, "deadband": 0.2}
GOALS = [(3, 0, 4), (0, 0.6, 3), (-3, 0, 3), (0, 0, 2), (5, -0.6, 4), (2, 0.3, 4)]  # speed, turn, s
SHIFT = 2.3


def main():
    env, _ = make_goal_env(stage=1, laser=False, randomize=False)
    sim = env.unwrapped
    hw = SimHardware(sim)
    obs, _ = sim.reset(seed=7, options={"physics": {"sensor_delay": 0, "action_delay": 0, **SECRET}})
    hw.counts = 0.0
    hw._remember(obs)
    ball = R.Robot(hw, "hardware/brain")
    rows, track = [], []
    t = 0.0
    for speed, turn, seconds in GOALS:
        ball.goal(speed=float(speed), turn=float(turn))
        for _ in range(round(seconds / R.DT)):
            drive, steer, chance, _ = ball.step()
            rows.append([t, speed, turn, 0, 3.9] + list(ball.frames[-1]) + [drive, steer, chance])
            p = sim.body.privileged(sim.model, sim.data)
            track.append((t + SHIFT, *p["position"][:2], *p["velocity"][:2]))
            t += R.DT
    with open("real_logs/fake_drive.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["time", "goal_speed", "goal_turn", "bumps", "battery_v"] + FRAME
                   + ["drive_cmd", "steer_cmd", "bump_chance"])
        w.writerows(rows)
    track = np.array(track)
    speed = np.hypot(track[:, 3], track[:, 4])
    direction = np.unwrap(np.arctan2(track[:, 4], track[:, 3]))
    turn = np.gradient(direction, track[:, 0])
    turn[speed < 0.05] = np.nan
    with open("real_logs/fake_drive_track.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["time", "x_m", "y_m", "speed_m_s", "shell_spin_rad_s", "direction_rad", "turn_rad_s"])
        for (tt, x, y, _, _), s, d, tr in zip(track, speed, direction, turn):
            w.writerow([tt, x, y, s, s / 0.0889, d, tr])
    print(f"Fake drive: {t:.0f} s, secret physics {SECRET}, referee clock {SHIFT} s ahead")
    subprocess.run([sys.executable, "-m", "scripts.compare", "real_logs/fake_drive.csv", "--fit",
                    "--track", "real_logs/fake_drive_track.csv"], check=True)


if __name__ == "__main__":
    main()
