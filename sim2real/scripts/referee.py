"""The referee: where did the real ball actually go? (from a phone video filmed from above)

    python -m scripts.referee path\\to\\video.mov
    python -m scripts.referee video.mov --start 3 --end 40    (only that part, in seconds)
    python -m scripts.referee video.mov --measure            (set the scale by clicking a tape)

Filming: phone pointing straight down from ~1.5 m (stand on a chair, or tape it
to something), held still, whole path in view, plain floor. Start filming a
second before the ball moves.

How it works:
  1. The empty floor = the median of frames spread over the video (the ball is
     somewhere else in most of them).
  2. In each frame, what differs from the floor is the ball (and its shadow).
     The ball's center = the center of the biggest circle that fits inside that
     blob, which ignores the shadow's tail.
  3. Scale: the ball is 17.78 cm across, so its size in pixels gives meters
     (or click two marks on a tape measure with --measure).
Saves, next to the video name, in real_logs/: _track.csv (time, x, y, speed,
direction, turn rate), _track.png (path, speed, turning) and _check.mp4 (the
video with the tracked circle drawn on it: watch it to trust the numbers).
"""

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

BALL_DIAMETER = 0.1778  # m (Kaytee 7")
SHELL_RADIUS = BALL_DIAMETER / 2
WORK_WIDTH = 960        # frames are shrunk to this width (faster, enough detail)


def read_frames(path, start, end):
    video = cv2.VideoCapture(str(path))
    if not video.isOpened():
        raise SystemExit(f"Can't open {path}")
    fps = video.get(cv2.CAP_PROP_FPS) or 30.0
    video.set(cv2.CAP_PROP_POS_MSEC, start * 1000)
    frames, times = [], []
    while True:
        ok, frame = video.read()
        t = video.get(cv2.CAP_PROP_POS_MSEC) / 1000
        if not ok or (end and t > end):
            break
        scale = WORK_WIDTH / frame.shape[1]
        if scale < 1:
            frame = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        frames.append(frame)
        times.append(t)
    if not frames:
        raise SystemExit("No frames read (check --start/--end).")
    times = np.array(times)
    if np.all(times == 0) or np.any(np.diff(times) <= 0):  # some videos don't report times
        times = start + np.arange(len(frames)) / fps
    return frames, times, fps


def empty_floor(frames):
    pick = np.linspace(0, len(frames) - 1, min(60, len(frames))).astype(int)
    return np.median(np.stack([frames[i] for i in pick]), axis=0).astype(np.uint8)


def find_ball(frame, floor, last, max_jump):
    """(x, y, radius) in pixels, or None."""
    diff = cv2.absdiff(cv2.GaussianBlur(frame, (5, 5), 0), cv2.GaussianBlur(floor, (5, 5), 0)).max(axis=2)
    _, mask = cv2.threshold(diff, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if _ < 12:  # nothing really differs from the floor
        return None
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    best = None
    for i in range(1, count):
        if stats[i, cv2.CC_STAT_AREA] < 200:
            continue
        blob = (labels == i).astype(np.uint8)
        dist = cv2.distanceTransform(blob, cv2.DIST_L2, 5)
        r = float(dist.max())
        y, x = np.unravel_index(int(dist.argmax()), dist.shape)
        if last is not None and np.hypot(x - last[0], y - last[1]) > max_jump:
            continue
        score = r if last is None else r - 0.05 * np.hypot(x - last[0], y - last[1])
        if best is None or score > best[3]:
            best = (float(x), float(y), r, score)
    return best[:3] if best else None


def measure_scale(frame):
    """Click two marks on a tape measure; type the distance between them."""
    clicks = []
    shown = frame.copy()

    def on_click(event, x, y, *_):
        if event == cv2.EVENT_LBUTTONDOWN and len(clicks) < 2:
            clicks.append((x, y))
            cv2.circle(shown, (x, y), 5, (0, 0, 255), -1)
    cv2.namedWindow("click two tape marks, then press any key")
    cv2.setMouseCallback("click two tape marks, then press any key", on_click)
    while len(clicks) < 2:
        cv2.imshow("click two tape marks, then press any key", shown)
        cv2.waitKey(30)
    cv2.imshow("click two tape marks, then press any key", shown)
    cv2.waitKey(500)
    cv2.destroyAllWindows()
    cm = float(input("Distance between the two marks (cm): "))
    return np.hypot(clicks[1][0] - clicks[0][0], clicks[1][1] - clicks[0][1]) / (cm / 100)


def smooth(values, n=7):
    """Moving average that ignores gaps (nan)."""
    out = np.full_like(values, np.nan)
    half = n // 2
    for i in range(len(values)):
        window = values[max(0, i - half):i + half + 1]
        window = window[~np.isnan(window)]
        if len(window) >= 2:
            out[i] = window.mean()
    return out


def track(frames, times, fps, px_per_m=None):
    floor = empty_floor(frames)
    found, last = [], None
    for frame in frames:
        hit = find_ball(frame, floor, last, max_jump=frame.shape[1] * 0.15)
        found.append(hit)
        if hit:
            last = hit
    radii = [h[2] for h in found if h]
    if not radii:
        raise SystemExit("The ball was never found. Is the camera still, pointing down?")
    if px_per_m is None:
        px_per_m = 2 * np.median(radii) / BALL_DIAMETER
    x = np.array([h[0] if h else np.nan for h in found]) / px_per_m
    y = -np.array([h[1] if h else np.nan for h in found]) / px_per_m  # image y points down
    x, y = smooth(x, 9), smooth(y, 9)
    # Speed from positions 0.4 s apart (frame-to-frame differences are mostly noise).
    k = max(1, round(fps * 0.4) // 2)
    vx = np.full_like(x, np.nan)
    vy = np.full_like(y, np.nan)
    vx[k:-k] = (x[2 * k:] - x[:-2 * k]) / (times[2 * k:] - times[:-2 * k])
    vy[k:-k] = (y[2 * k:] - y[:-2 * k]) / (times[2 * k:] - times[:-2 * k])
    speed = np.hypot(vx, vy)
    direction = np.unwrap(np.nan_to_num(np.arctan2(vy, vx)))
    # Turning = change of direction over 0.8 s (shorter windows are mostly noise).
    k2 = max(1, round(fps * 0.8) // 2)
    turn = np.full_like(direction, np.nan)
    turn[k2:-k2] = (direction[2 * k2:] - direction[:-2 * k2]) / (times[2 * k2:] - times[:-2 * k2])
    turn = smooth(turn, 9)
    turn[speed < 0.05] = np.nan  # direction of motion means nothing when (almost) still
    return dict(found=found, px_per_m=px_per_m, x=x - np.nanmean(x[:5]), y=y - np.nanmean(y[:5]),
                speed=speed, direction=direction, turn=turn)


def save(result, frames, times, fps, stem):
    out = Path("real_logs")
    out.mkdir(exist_ok=True)
    with open(out / f"{stem}_track.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["time", "x_m", "y_m", "speed_m_s", "shell_spin_rad_s", "direction_rad", "turn_rad_s"])
        for i, t in enumerate(times):
            w.writerow([f"{t:.3f}"] + [f"{result[k][i]:.4f}" for k in ("x", "y", "speed")]
                       + [f"{result['speed'][i] / SHELL_RADIUS:.3f}",
                          f"{result['direction'][i]:.4f}", f"{result['turn'][i]:.4f}"])

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    axes[0].plot(result["x"], result["y"], "-", color="tab:orange")
    axes[0].plot(result["x"][0], result["y"][0], "go", label="start")
    axes[0].set_aspect("equal")
    axes[0].set_title("Path seen from above (m)")
    axes[0].legend()
    axes[0].grid(alpha=0.3)
    axes[1].plot(times, result["speed"] / SHELL_RADIUS)
    axes[1].set_title("Rolling speed (rad/s of shell spin; m/s x 11.2)")
    axes[1].set_xlabel("time (s)")
    axes[1].grid(alpha=0.3)
    axes[2].plot(times, result["turn"])
    axes[2].set_title("Turning (rad/s, + = left)")
    axes[2].set_xlabel("time (s)")
    axes[2].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / f"{stem}_track.png", dpi=90)

    h, w = frames[0].shape[:2]
    video = cv2.VideoWriter(str(out / f"{stem}_check.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for frame, hit in zip(frames, result["found"]):
        frame = frame.copy()
        if hit:
            cv2.circle(frame, (int(hit[0]), int(hit[1])), int(hit[2]), (0, 255, 0), 2)
            cv2.circle(frame, (int(hit[0]), int(hit[1])), 3, (0, 0, 255), -1)
        else:
            cv2.putText(frame, "ball not found", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        video.write(frame)
    video.release()
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("video")
    parser.add_argument("--start", type=float, default=0.0, help="seconds")
    parser.add_argument("--end", type=float, default=0.0, help="seconds (0 = to the end)")
    parser.add_argument("--measure", action="store_true", help="set the scale with a tape measure")
    args = parser.parse_args()

    frames, times, fps = read_frames(args.video, args.start, args.end)
    print(f"Read {len(frames)} frames ({times[-1] - times[0]:.1f} s at {fps:.0f} fps)")
    px_per_m = measure_scale(frames[0]) if args.measure else None
    result = track(frames, times, fps, px_per_m)
    tracked = np.mean([h is not None for h in result["found"]])
    radii = np.array([h[2] for h in result["found"] if h])
    print(f"Ball found in {tracked:.0%} of frames. Scale: {result['px_per_m']:.0f} pixels per meter"
          + ("" if args.measure else f" (from the ball's size; it varied {radii.std() / radii.mean():.0%})"))
    dist = np.nansum(np.hypot(np.diff(result["x"]), np.diff(result["y"])))
    print(f"Distance rolled: {dist:.2f} m, top speed {np.nanmax(result['speed']):.2f} m/s "
          f"({np.nanmax(result['speed']) / SHELL_RADIUS:.1f} rad/s of shell spin)")
    out = save(result, frames, times, fps, Path(args.video).stem)
    print(f"Saved {out}/{Path(args.video).stem}_track.csv, _track.png and _check.mp4 "
          "(watch _check.mp4: the green circle should sit on the ball)")


if __name__ == "__main__":
    main()
