"""The referee: where did the real ball actually go? (from a phone video filmed from above)

    python -m scripts.referee path\\to\\video.mov
    python -m scripts.referee video.mov --start 3 --end 40    (only that part, in seconds)
    python -m scripts.referee video.mov --measure            (set the scale by clicking a tape: do this)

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


def steady(frames):
    """Line every frame up with the first one (a hand-held phone moves a pixel or
    two, which makes every tile edge look like a change). Works on small copies
    for speed; small shifts and turns only."""
    small = lambda f: cv2.GaussianBlur(cv2.cvtColor(cv2.resize(f, None, fx=0.25, fy=0.25),  # noqa: E731
                                                    cv2.COLOR_BGR2GRAY), (3, 3), 0).astype(np.float32)
    ref = small(frames[0])
    warp = np.eye(2, 3, dtype=np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 50, 1e-4)
    out, moved = [], []
    limit = ref.shape[1] * 0.06  # a phone held still moves a few pixels, not this much
    h_s, w_s = ref.shape

    def mismatch(img, m):
        moved_img = cv2.warpAffine(img, m, (w_s, h_s), flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP,
                                   borderMode=cv2.BORDER_REPLICATE)
        return float(np.mean(np.abs(moved_img - ref)))
    still = np.eye(2, 3, dtype=np.float32)
    for f in frames:
        img = small(f)
        try:
            _, new = cv2.findTransformECC(ref, img, warp.copy(), cv2.MOTION_EUCLIDEAN, criteria, None, 5)
        except cv2.error:
            new = warp
        # Keep an alignment only if it's believable and really matches better: floors
        # with repeating lines (tiles, boards) can make it slide along them.
        candidates = [still] + ([new] if np.hypot(*new[:, 2]) < limit and abs(new[0, 1]) < 0.05 else [])
        warp = min(candidates, key=lambda m: mismatch(img, m))
        full = warp.copy()
        full[:, 2] *= 4  # back to full-size pixels
        moved.append(float(np.hypot(*full[:, 2])))
        h, w = f.shape[:2]
        out.append(cv2.warpAffine(f, full, (w, h), flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP,
                                  borderMode=cv2.BORDER_REPLICATE))
    return out, max(moved)


def empty_floor(frames):
    pick = np.linspace(0, len(frames) - 1, min(60, len(frames))).astype(int)
    return np.median(np.stack([frames[i] for i in pick]), axis=0).astype(np.uint8)


def find_ball(frame, floor, last, max_jump):
    """(x, y, radius) in pixels, or None. The clear ball barely differs from the
    floor (you see the floor through it): what shows is its rim, shine and
    insides. So: small differences count, and each outline is filled in."""
    frame = frame.astype(np.float32)
    # The phone keeps adjusting brightness: match this frame to the floor first.
    frame *= np.median(floor) / max(np.median(frame), 1)
    # Only what's BRIGHTER than the floor: the shell's rim and shine. Its shadow
    # and motion-blur trail are darker, and would drag the center backward.
    diff = (cv2.GaussianBlur(frame, (5, 5), 0)
            - cv2.GaussianBlur(floor.astype(np.float32), (5, 5), 0)).max(axis=2).clip(0, None)
    noise = np.median(diff)
    mask = (diff > max(14.0, 4 * noise)).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))   # leftover thin lines
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best = None
    for c in contours:
        (cx, cy), r = cv2.minEnclosingCircle(c)
        if r < 6 or r > frame.shape[1] * 0.2:
            continue
        area = cv2.contourArea(c)
        if area / (np.pi * r * r) < 0.35:  # long thin things (a shadow edge, a line) aren't the ball
            continue
        # Center = the middle of the biggest circle inside the blob (ignores a shadow's
        # tail). Computed only in the blob's own box, which is fast.
        bx, by, bw, bh = cv2.boundingRect(c)
        filled = np.zeros((bh + 2, bw + 2), np.uint8)
        cv2.drawContours(filled, [c], -1, 1, -1, offset=(1 - bx, 1 - by))
        dist = cv2.distanceTransform(filled, cv2.DIST_L2, 5)
        y, x = np.unravel_index(int(dist.argmax()), dist.shape)
        x, y = x + bx - 1, y + by - 1
        radius = float(dist.max())
        if last is not None and np.hypot(x - last[0], y - last[1]) > max_jump:
            continue
        score = area if last is None else area - 50 * np.hypot(x - last[0], y - last[1])
        if best is None or score > best[3]:
            best = (float(x), float(y), radius, score)
    return best[:3] if best else None


def measure_scale(frame):
    """Click two marks on a tape measure; type the distance between them."""
    name = "Click the two tape marks"
    shrink = min(1.0, 800 / frame.shape[0], 1200 / frame.shape[1])  # fit on a laptop screen
    shown = cv2.resize(frame, None, fx=shrink, fy=shrink)
    clicks = []

    def on_click(event, x, y, *_):
        if event == cv2.EVENT_LBUTTONDOWN and len(clicks) < 2:
            clicks.append((x / shrink, y / shrink))
            cv2.circle(shown, (x, y), 6, (0, 0, 255), -1)

    print("A window opened (check the taskbar if you don't see it): click the two tape marks.")
    cv2.namedWindow(name, cv2.WINDOW_AUTOSIZE)
    cv2.moveWindow(name, 40, 40)
    try:
        cv2.setWindowProperty(name, cv2.WND_PROP_TOPMOST, 1)
    except cv2.error:
        pass
    cv2.setMouseCallback(name, on_click)
    while len(clicks) < 2:
        cv2.imshow(name, shown)
        cv2.waitKey(30)
    cv2.imshow(name, shown)
    cv2.waitKey(500)
    cv2.destroyAllWindows()
    cm = float(input("Distance between the two marks (cm): "))
    return np.hypot(clicks[1][0] - clicks[0][0], clicks[1][1] - clicks[0][1]) / (cm / 100)


def smooth(values, n=7):
    """Moving average that ignores gaps (nan) and never fills one in."""
    out = np.full_like(values, np.nan)
    half = n // 2
    for i in range(len(values)):
        if np.isnan(values[i]):
            continue
        window = values[max(0, i - half):i + half + 1]
        window = window[~np.isnan(window)]
        if len(window) >= 2:
            out[i] = window.mean()
    return out


def track(frames, times, fps, px_per_m=None):
    floor = empty_floor(frames)
    found, last, missing = [], None, 0
    for frame in frames:
        hit = find_ball(frame, floor, last, max_jump=frame.shape[1] * 0.15)
        found.append(hit)
        if hit:
            last, missing = hit, 0
        else:
            missing += 1
            if missing > fps / 3:  # gone a while: it may come back anywhere
                last = None
    radii = [h[2] for h in found if h]
    if not radii:
        raise SystemExit("The ball was never found. Is the camera still, pointing down?")
    if px_per_m is None:
        px_per_m = 2 * np.median(radii) / BALL_DIAMETER
    x = np.array([h[0] if h else np.nan for h in found]) / px_per_m
    y = -np.array([h[1] if h else np.nan for h in found]) / px_per_m  # image y points down
    x, y = smooth(x, 9), smooth(y, 9)
    # Pieces of track: a new piece starts whenever the ball was lost, so speeds and
    # distances never bridge a gap (the ball may have left the picture and come back).
    piece = np.cumsum(np.isnan(x))
    # Speed from positions 0.4 s apart (frame-to-frame differences are mostly noise).
    k = max(1, round(fps * 0.4) // 2)
    vx = np.full_like(x, np.nan)
    vy = np.full_like(y, np.nan)
    vx[k:-k] = (x[2 * k:] - x[:-2 * k]) / (times[2 * k:] - times[:-2 * k])
    vy[k:-k] = (y[2 * k:] - y[:-2 * k]) / (times[2 * k:] - times[:-2 * k])
    broken = np.zeros_like(x, bool)
    broken[k:-k] = piece[2 * k:] != piece[:-2 * k]
    vx[broken] = vy[broken] = np.nan
    speed = np.hypot(vx, vy)
    direction = np.unwrap(np.nan_to_num(np.arctan2(vy, vx)))
    # Turning = change of direction over 0.8 s (shorter windows are mostly noise).
    k2 = max(1, round(fps * 0.8) // 2)
    turn = np.full_like(direction, np.nan)
    turn[k2:-k2] = (direction[2 * k2:] - direction[:-2 * k2]) / (times[2 * k2:] - times[:-2 * k2])
    gap = np.zeros_like(x, bool)
    gap[k2:-k2] = (piece[2 * k2:] != piece[:-2 * k2]) | np.isnan(speed[2 * k2:]) | np.isnan(speed[:-2 * k2])
    turn[gap] = np.nan
    turn = smooth(turn, 9)
    turn[speed < 0.05] = np.nan  # direction of motion means nothing when (almost) still
    first = int(np.argmax(~np.isnan(x)))
    return dict(found=found, px_per_m=px_per_m, piece=piece, x=x - x[first], y=y - y[first],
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
    parser.add_argument("--scale", type=float, default=0.0, help="pixels per meter, if known")
    args = parser.parse_args()

    frames, times, fps = read_frames(args.video, args.start, args.end)
    print(f"Read {len(frames)} frames ({times[-1] - times[0]:.1f} s at {fps:.0f} fps)")
    frames, moved = steady(frames)
    print(f"Steadied the video (the phone moved up to {moved:.0f} pixels"
          + ("; that's a lot: hold it stiller or prop it up" if moved > 40 else "") + ")")
    px_per_m = measure_scale(frames[0]) if args.measure else (args.scale or None)
    result = track(frames, times, fps, px_per_m)
    tracked = np.mean([h is not None for h in result["found"]])
    radii = np.array([h[2] for h in result["found"] if h])
    print(f"Ball found in {tracked:.0%} of frames. Scale: {result['px_per_m']:.0f} pixels per meter"
          + ("" if args.measure or args.scale else
             f" -- ROUGH, guessed from the ball's size (it varied {radii.std() / radii.mean():.0%});"
             " use --measure with a tape on the floor for real numbers"))
    steps = np.hypot(np.diff(result["x"]), np.diff(result["y"]))
    steps[np.diff(result["piece"]) != 0] = np.nan  # don't count jumps across gaps
    dist = np.nansum(steps)
    print(f"Distance rolled: {dist:.2f} m, top speed {np.nanmax(result['speed']):.2f} m/s "
          f"({np.nanmax(result['speed']) / SHELL_RADIUS:.1f} rad/s of shell spin)")
    out = save(result, frames, times, fps, Path(args.video).stem)
    print(f"Saved {out}/{Path(args.video).stem}_track.csv, _track.png and _check.mp4 "
          "(watch _check.mp4: the green circle should sit on the ball)")


if __name__ == "__main__":
    main()
