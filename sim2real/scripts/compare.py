"""Real vs. simulated ball: replay a real drive in the simulation and compare.

    python -m scripts.compare real_logs\\2026-10-20_15-30-00.csv
    python -m scripts.compare real_logs\\DRIVE.csv --track real_logs\\IMG_5100_track.csv
    python -m scripts.compare real_logs\\DRIVE.csv --fit

The drive log (from scripts/remote.py) has, every 20 ms, what the real ball's
sensors said and the motor/steer commands it sent. This feeds the SAME commands
into the simulated ball (no brain involved: a pure physics comparison) and plots
both: rolling speed, turning, and how far the pendulum leans forward and
sideways. Where the lines disagree, the simulation is wrong about the real ball.

--fit  tries a grid of motor strength, motor top speed and dead band, and
       reports the settings that make the simulation match best (and plots them).
--track adds the referee's measurements (scripts/referee.py) of the same drive,
       lined up in time automatically.
Saves real_logs/<log name>_compare.png.
"""

import argparse
import csv
import itertools
from pathlib import Path

import numpy as np

from envs.robot_env import make_ball_env

FRAME = ["gravity_x", "gravity_y", "gravity_z", "gyro_x", "gyro_y", "gyro_z",
         "accel_x", "accel_y", "accel_z", "drive_speed", "last_drive", "last_steer"]
DEFAULT_PHYSICS = {"motor_speed": 1.0, "motor_strength": 1.0, "deadband": 0.12}
GRID = {"motor_speed": [0.6, 0.8, 1.0, 1.2, 1.4],
        "motor_strength": [0.6, 0.8, 1.0, 1.2, 1.4],
        "deadband": [0.05, 0.12, 0.2]}
SHELL_RADIUS = 0.0889


def load_drive(path):
    rows = list(csv.DictReader(open(path)))
    if not rows:
        raise SystemExit(f"{path} is empty")
    get = lambda k: np.array([float(r[k]) for r in rows])  # noqa: E731
    return {"time": get("time") - float(rows[0]["time"]),
            "frames": np.stack([get(k) for k in FRAME], axis=1),
            "commands": np.stack([get("drive_cmd"), get("steer_cmd")], axis=1)}


def features(frames):
    """Per step: rolling speed (rad/s of the drive), turning (rad/s, + left),
    forward lean and sideways lean of the pendulum (degrees)."""
    down = frames[:, 0:3]
    up = -down / (np.linalg.norm(down, axis=1, keepdims=True) + 1e-9)
    gyro = frames[:, 3:6] * 5.0
    speed = frames[:, 9] * 15.0
    turn = (gyro * up).sum(axis=1)
    k = 4  # average over 4 steps, like the brain's goals
    kernel = np.ones(k) / k
    return {"speed": np.convolve(speed, kernel, "same"), "turn": np.convolve(turn, kernel, "same"),
            "lean_forward": np.degrees(np.arcsin(np.clip(down[:, 0], -1, 1))),
            "lean_sideways": np.degrees(np.arcsin(np.clip(down[:, 1], -1, 1)))}


def replay(commands, physics, seed=0):
    """Run the real commands through the simulated ball; returns its frames."""
    env = make_ball_env(stage=1, laser=False, randomize=False, episode_seconds=len(commands) * 0.02 + 5)
    obs, _ = env.reset(seed=seed, options={"physics": {"sensor_delay": 0, "action_delay": 0, **physics}})
    frames = [obs]
    for cmd in commands[:-1]:
        obs, *_ = env.step(cmd)
        frames.append(obs)
    return np.array(frames)


def mismatch(real, sim):
    """One number: how different the simulated drive looks from the real one."""
    moving = np.abs(real["speed"]) > 0.3
    parts = [np.sqrt(np.mean((real["speed"] - sim["speed"]) ** 2)) / 3.0,
             np.sqrt(np.mean((real["turn"] - sim["turn"]) ** 2)) / 0.5,
             np.sqrt(np.mean((real["lean_forward"] - sim["lean_forward"])[moving] ** 2)) / 10.0
             if moving.any() else 0.0]
    return float(sum(parts))


def fit(drive, real):
    best = None
    names = list(GRID)
    for values in itertools.product(*GRID.values()):
        physics = dict(zip(names, values))
        score = mismatch(real, features(replay(drive["commands"], physics)))
        if best is None or score < best[0]:
            best = (score, physics)
    return best


def shell_spin(frames):
    """How fast the shell really spins (rad/s): the motor's speed relative to the
    pendulum plus the pendulum's own swing (the same as brain/odometry.py)."""
    spin = frames[:, 9] * 15.0 + frames[:, 4] * 5.0
    return np.convolve(spin, np.ones(10) / 10, "same")


def align_track(drive_time, real_speed, track_path):
    """Load the referee's track and shift its clock to the drive log's, by lining
    up the rolling speed (the referee sees m/s, the ball measures rad/s)."""
    rows = list(csv.DictReader(open(track_path)))
    t = np.array([float(r["time"]) for r in rows])
    spin = np.array([float(r["shell_spin_rad_s"]) for r in rows])
    turn = np.array([float(r["turn_rad_s"]) for r in rows])
    grid = np.arange(0, drive_time[-1], 0.02)
    ball = np.interp(grid, drive_time, np.abs(real_speed))
    best = (-np.inf, 0.0)
    for shift in np.arange(t[0] - grid[-1], t[-1], 0.02):  # track time = drive time + shift
        seen = np.interp(grid + shift, t, np.nan_to_num(spin), left=np.nan, right=np.nan)
        ok = ~np.isnan(seen)
        if ok.sum() < len(grid) * 0.3:
            continue
        score = np.corrcoef(ball[ok], seen[ok])[0, 1]
        if score > best[0]:
            best = (score, shift)
    score, shift = best
    return {"time": t - shift, "spin": spin, "turn": turn, "shift": shift, "match": score}


def plot(drive, real, sims, track, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t = drive["time"]
    fig, axes = plt.subplots(5, 1, figsize=(13, 14), sharex=True)
    axes[0].plot(t, drive["commands"][:, 0], label="drive command")
    axes[0].plot(t, drive["commands"][:, 1], label="steer command")
    axes[0].set_ylabel("command (-1..1)")
    panels = [("speed", "rolling speed (rad/s)"), ("turn", "turning (rad/s, + left)"),
              ("lean_forward", "pendulum leans forward (deg)"),
              ("lean_sideways", "pendulum leans sideways (deg)")]
    styles = ["tab:orange", "tab:green"]
    for ax, (key, label) in zip(axes[1:], panels):
        ax.plot(t, real[key], color="k", lw=1.5, label="real ball (its sensors)")
        for (name, sim), color in zip(sims.items(), styles):
            ax.plot(t, sim[key], color=color, lw=1.2, label=f"simulation, {name}")
        ax.set_ylabel(label)
    if track is not None:
        # A video can't tell forward from backward: borrow the ball's own sign.
        sign = np.sign(np.interp(track["time"], t, real["speed"]))
        axes[1].plot(track["time"], sign * track["spin"], ":", color="tab:purple", lw=1.5,
                     label="referee video (m/s / shell radius)")
        axes[2].plot(track["time"], track["turn"], ":", color="tab:purple", lw=1.5, label="referee video")
    lim = 1.5 * max(np.abs(real["turn"]).max(), 0.5)
    axes[2].set_ylim(-lim, lim)
    for ax in axes:
        ax.grid(alpha=0.3)
        ax.legend(loc="upper right", fontsize=8)
    axes[-1].set_xlabel("time (s)")
    fig.suptitle("Same commands, real ball vs. simulation")
    fig.tight_layout()
    fig.savefig(out, dpi=80)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("log", help="a drive log from scripts/remote.py (real_logs/*.csv)")
    parser.add_argument("--track", help="the referee's _track.csv of the same drive")
    parser.add_argument("--fit", action="store_true", help="find the physics that match best")
    args = parser.parse_args()

    drive = load_drive(args.log)
    real = features(drive["frames"])
    print(f"Drive: {drive['time'][-1]:.1f} s, {len(drive['time'])} steps")
    sims = {"as designed": features(replay(drive["commands"], DEFAULT_PHYSICS))}
    print(f"Simulation as designed: mismatch {mismatch(real, sims['as designed']):.2f} (0 = identical)")
    if args.fit:
        n = int(np.prod([len(v) for v in GRID.values()]))
        print(f"Trying {n} physics settings (a few minutes)...")
        score, physics = fit(drive, real)
        sims["best fit"] = features(replay(drive["commands"], physics))
        print(f"Best fit: mismatch {score:.2f} with " + ", ".join(f"{k} {v}" for k, v in physics.items()))
        print("  (motor_speed/motor_strength are multiples of the design values; deadband is the"
              " smallest command that moves the motor)")
    track = None
    if args.track:
        track = align_track(drive["time"], shell_spin(drive["frames"]), args.track)
        print(f"Referee track lined up: its clock = drive clock + {track['shift']:.2f} s "
              f"(speed match {track['match']:.2f}; above 0.7 is a good lineup)")
    out = Path(args.log).with_name(Path(args.log).stem + "_compare.png")
    plot(drive, real, sims, track, out)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
