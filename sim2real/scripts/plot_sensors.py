"""Plot perfect sensor values vs. what the brain actually receives.

Run from the sim2real folder:
    python -m scripts.plot_sensors
Saves outputs/sensors.png and opens a window with the plot.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from envs.robot_env import make_ball_env

# A short scripted drive: (seconds, [drive, steer])
SCRIPT = [(1.0, [0.0, 0.0]), (2.0, [0.6, 0.0]), (2.0, [0.6, 0.8]), (2.0, [0.0, 0.0])]
SHOW = ["gravity_x", "gyro_z", "accel_x", "drive_speed"]


def main():
    env = make_ball_env()
    env.reset(seed=7)
    n_sensors = len(env.body.channels)
    times, clean, seen = [], [], []

    for seconds, action in SCRIPT:
        for _ in range(round(seconds / 0.02)):
            obs, *_ = env.step(action)
            times.append(env.data.time)
            clean.append(env.body.read_sensors(env.model, env.data))
            seen.append(obs[:n_sensors] * env.sensors.scale)  # back to physical units

    clean, seen = np.array(clean), np.array(seen)
    names = env.obs_names[:n_sensors]
    fig, axes = plt.subplots(len(SHOW), 1, figsize=(10, 9), sharex=True)
    for ax, name in zip(axes, SHOW):
        i = names.index(name)
        ax.plot(times, seen[:, i], lw=1, color="tab:orange", label="what the brain gets")
        ax.plot(times, clean[:, i], lw=1.5, color="tab:blue", label="perfect (sim truth)")
        ax.set_ylabel(name)
        ax.grid(alpha=0.3)
    axes[0].legend(loc="upper left")
    axes[0].set_title(f"Sensor delay this episode: {env.sensors.delay} steps "
                      f"({env.sensors.delay * 20} ms)")
    t = 0.0
    for seconds, action in SCRIPT:  # label each part of the drive
        axes[-1].annotate(f"drive {action[0]}, steer {action[1]}", (t + 0.05, 0.02),
                          xycoords=("data", "axes fraction"), fontsize=8)
        t += seconds
        for ax in axes:
            ax.axvline(t, color="gray", lw=0.5)
    axes[-1].set_xlabel("time (s)")
    fig.tight_layout()

    out = Path("outputs") / "sensors.png"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=120)
    print(f"Saved {out}")
    plt.show()


if __name__ == "__main__":
    main()
