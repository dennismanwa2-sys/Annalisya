"""Check the referee on a fake video with a known path.

    python -m scripts.test_referee

Draws a clear ball (rim, orange pendulum inside, shadow, glare, camera shake
and noise) rolling along a curve on a wooden floor, runs scripts/referee.py on
it, and compares with the true path.
Reference: position ~1-2 cm off, speed ~0.02 m/s off, turning ~0.05 rad/s off.
"""

import csv
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

OUT = Path("real_logs") / "fake_roll.mp4"


def make_video():
    W, H, FPS, SEC, PXM = 1280, 720, 30, 8, 400.0
    rng = np.random.default_rng(0)
    floor = (rng.normal(0, 1, (H // 8, W // 8, 3)) * 12 + [120, 150, 175]).clip(0, 255).astype(np.uint8)
    floor = cv2.resize(floor, (W, H), interpolation=cv2.INTER_CUBIC)
    for x in range(0, W, 160): cv2.line(floor, (x, 0), (x, H), (100, 125, 150), 2)  # floorboards
    t = np.arange(SEC * FPS) / FPS
    # still for 1 s, then a curve
    s = np.clip(t - 1, 0, None)
    truth_x = 0.4 + 0.3 * s
    truth_y = 0.9 + 0.35 * np.sin(0.5 * s)
    r = 0.1778 / 2 * PXM
    vw = cv2.VideoWriter(str(OUT), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    for i in range(len(t)):
        f = floor.copy().astype(np.float32)
        cx, cy = truth_x[i] * PXM + rng.normal(0, 0.7), H - truth_y[i] * PXM + rng.normal(0, 0.7)
        shadow = np.zeros((H, W), np.float32)
        cv2.ellipse(shadow, (int(cx + 14), int(cy + 12)), (int(r * 1.05), int(r * 0.9)), 20, 0, 360, 1, -1)
        shadow = cv2.GaussianBlur(shadow, (31, 31), 0)
        f *= (1 - 0.35 * shadow)[..., None]
        disk = np.zeros((H, W), np.float32)
        cv2.circle(disk, (int(cx), int(cy)), int(r), 1, -1)
        f = f * (1 - 0.12 * disk[..., None]) + 45 * disk[..., None]          # clear shell: shiny, brighter
        cv2.circle(f, (int(cx), int(cy)), int(r), (200, 210, 220), 2)        # rim
        ang = 0.3 * np.sin(3 * t[i])
        box = cv2.boxPoints(((cx + 6 * np.sin(ang), cy), (0.065 * PXM, 0.05 * PXM), np.degrees(ang)))
        cv2.fillPoly(f, [box.astype(np.int32)], (40, 140, 230))              # orange pendulum
        cv2.line(f, (int(cx), int(cy - r * 0.85)), (int(cx), int(cy + r * 0.85)), (90, 90, 90), 5)  # yoke
        cv2.circle(f, (int(cx - r * 0.4), int(cy - r * 0.4)), 6, (255, 255, 255), -1)  # glare
        f += rng.normal(0, 3, f.shape)
        vw.write(f.clip(0, 255).astype(np.uint8))
    vw.release()
    return t, truth_x, truth_y


def main():
    OUT.parent.mkdir(exist_ok=True)
    t, tx, ty = make_video()
    # True scale: 400 px/m drawn, frames shrunk to 960 of 1280 px wide by the referee.
    subprocess.run([sys.executable, "-m", "scripts.referee", str(OUT), "--scale", "300"], check=True)
    rows = list(csv.DictReader(open(OUT.parent / "fake_roll_track.csv")))
    get = lambda k: np.array([float(r[k]) for r in rows])  # noqa: E731
    x, y, speed, turn = get("x_m"), get("y_m"), get("speed_m_s"), get("turn_rad_s")
    true_speed = np.hypot(np.gradient(tx, t), np.gradient(ty, t))
    true_dir = np.unwrap(np.arctan2(np.gradient(ty, t), np.gradient(tx, t)))
    true_turn = np.gradient(true_dir, t)
    moving = slice(60, -20)
    print(f"Referee vs. truth: position {np.nanmedian(np.hypot(x - tx + tx[0], y - ty + ty[0])) * 100:.1f} cm off, "
          f"speed {np.nanmedian(abs(speed - true_speed)[moving]):.3f} m/s off, "
          f"turning {np.nanmedian(abs(turn - true_turn)[moving]):.3f} rad/s off (medians)")


if __name__ == "__main__":
    main()
