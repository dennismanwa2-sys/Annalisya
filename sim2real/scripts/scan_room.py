"""Mapping by sight vs. by touch, in the furnished test room.

    python -m scripts.scan_room
    python -m scripts.scan_room --explore 120 --seeds 0 1 2

For each seed (same room, same start spot), explores for --explore seconds
twice: Roomba-style by touch (scripts/map_room.py), and by laser scans (roll a
small circle, go to the edge of what it has seen, scan again). Scores:
  found     share of the real walls/furniture edges (within 1.5 m of where it
            went) that ended up on the map, within 10 cm
  accurate  share of map wall squares within 15 cm of something real
  bumps     times it really hit something while exploring
then runs the same errands with each map (reached targets, real bumps).
Saves outputs/scan_map.png (both maps of the first seed side by side).

First results (Oct 15, 120 s, rooms 0-2), touch -> sight:
  found     3% / 6% / 3%  ->  18% / 19% / 22%   (laser finds 3-7x more)
  accurate  42% / 79% / 50%  ->  55% / 56% / 72%
  bumps exploring  23 / 21 / 21  ->  13 / 9 / 21
  errands reached  4 / 5 / 3  ->  5 / 1 / 6 (of 6)
Walls drawn from far away come out smeared/rotated when the position estimate
drifts, and in room 1 the map then blocked the errand paths.

Scan matching (Oct 15): a loose version (correct whenever it scores better)
gave 97-100% accurate maps in two rooms but once lined up wrong (position
1 m off). The strict version (enough hits, clear gain, not ambiguous) rarely
acts (0-1 corrections per 2 minutes). Runs with 0 corrections still differed a
lot from the same room without matching: the simulated runs aren't repeatable
(tiny numeric differences grow), so a handful of rooms can't tell small
improvements apart. Compare methods over many rooms (--seeds 0 1 ... 19).

20 rooms (Oct 15, 120 s each, scans fixed to one full turn), paired per room
against laser without matching:
  careful matching: map accuracy 64% -> 79% (+15 +- 7 points, better in 15
                    of 20 rooms), position error 0.41 -> 0.30 m (-0.11 +- 0.06)
  eager matching:   accuracy +8 +- 7, position -0.09 +- 0.07 (weaker, noisier)
  errands (reached, bumps): no clear difference for either.
Careful matching stays on (the default).
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from brain.bump_map import FREE, WALL
from scripts.map_room import errands, object_positions, pick_targets, wall_errors
from tasks.laser_scan import explore_by_sight
from tasks.mapping import Ball, explore
from worlds.stages import FURNITURE, HALF


def surfaces(step=0.05):
    """Points along every real wall and furniture edge (world frame)."""
    pts = []
    for a in np.arange(-HALF, HALF, step):
        pts += [(a, -HALF), (a, HALF), (-HALF, a), (HALF, a)]
    for x, y, hx, hy in FURNITURE.values():
        for a in np.arange(-hx, hx, step):
            pts += [(x + a, y - hy), (x + a, y + hy)]
        for a in np.arange(-hy, hy, step):
            pts += [(x - hx, y + a), (x + hx, y + a)]
    return np.array(pts)


def found_share(ball, visited):
    """Share of real surface points near where it went that are on the map."""
    state = ball.map.state()
    walls = np.array([ball.map.center(i, j) for i, j in zip(*np.nonzero(state == WALL))])
    pts = np.array([ball.to_map(p) for p in surfaces()])
    near = np.min(np.linalg.norm(pts[:, None] - np.array(visited)[None], axis=2), axis=1) < 1.5
    pts = pts[near]
    if len(walls) == 0 or len(pts) == 0:
        return 0.0, len(pts)
    d = np.min(np.linalg.norm(pts[:, None] - walls[None], axis=2), axis=1)
    return float(np.mean(d < 0.10)), len(pts)


def run(method, seed, seconds, n_targets):
    rng = np.random.default_rng(seed)
    ball = Ball(stage=2, seed=seed, furniture=True)
    ball.start()
    objects = object_positions(ball)
    visited = []
    step = ball.step

    def tracking_step(target, mask):
        hit = step(target, mask)
        visited.append(ball.true_map_position().copy())
        return hit
    ball.step = tracking_step
    extra = ""
    if method == "touch":
        explore(ball, seconds, rng)
    else:
        mode = {"sight": False, "match": "strict", "loose": "loose"}[method]
        _, scanner = explore_by_sight(ball, seconds, rng, match=mode)
        extra = f" (scans lined up: {len(scanner.corrections)})" if mode else ""
    explore_bumps = ball.true_bumps
    drift = np.linalg.norm(ball.true_map_position() - [ball.odometry.x, ball.odometry.y])
    found, n = found_share(ball, visited[::10])
    errors = wall_errors(ball, objects, True)
    accurate = float(np.mean(errors < 0.15)) if len(errors) else 0.0
    targets = [ball.to_map(p) for p in pick_targets(np.random.default_rng(100 + seed), objects, True, n_targets)]
    reached, bumps, _ = errands(ball, targets, use_map=True)
    print(f"  {method:5}: position off by {drift:.2f} m, found {found:4.0%} of {n} edge points, map {accurate:4.0%} accurate "
          f"({len(errors)} wall squares), hit things {explore_bumps:3d} times exploring; "
          f"errands: reached {reached}/{len(targets)}, hit things {bumps} times{extra}", flush=True)
    result = {"method": method, "seed": seed, "drift_m": float(drift), "found": found,
              "accurate": accurate, "explore_bumps": int(explore_bumps), "reached": int(reached),
              "targets": len(targets), "errand_bumps": int(bumps)}
    return ball, objects, targets, result


def draw(panels, out):
    fig, axes = plt.subplots(1, len(panels), figsize=(7.5 * len(panels), 7.5))
    for ax, (title, ball, targets) in zip(axes, panels):
        state = ball.map.state()
        n, cell = ball.map.n, ball.map.cell
        extent = [(-ball.map.origin) * cell, (n - ball.map.origin) * cell] * 2
        image = np.full(state.shape, 0.75)
        image[state == FREE] = 1.0
        image[state == WALL] = 0.0
        ax.imshow(image.T, origin="lower", extent=extent, cmap="gray", vmin=0, vmax=1)
        corners = [(-HALF, -HALF), (HALF, -HALF), (HALF, HALF), (-HALF, HALF), (-HALF, -HALF)]
        ax.plot(*np.array([ball.to_map(c) for c in corners]).T, "-", color="tab:red", lw=1.2)
        for x, y, hx, hy in FURNITURE.values():
            box = [(x - hx, y - hy), (x + hx, y - hy), (x + hx, y + hy), (x - hx, y + hy), (x - hx, y - hy)]
            ax.plot(*np.array([ball.to_map(c) for c in box]).T, "-", color="tab:red", lw=1.2)
        ax.plot(0, 0, "o", color="tab:green", ms=8)
        lim = HALF * 1.6 + 0.3
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_title(title)
    fig.suptitle("black = wall on its map, white = open floor it knows, gray = unknown; red = the real room")
    fig.tight_layout()
    fig.savefig(out, dpi=90)


def summarize(path):
    rows = [json.loads(line) for line in open(path)]
    print(f"{'method':7} {'rooms':>5} {'drift m':>8} {'found':>6} {'accurate':>9} "
          f"{'bumps exploring':>16} {'errands reached':>16} {'errand bumps':>13}")
    for method in dict.fromkeys(r["method"] for r in rows):
        r = [x for x in rows if x["method"] == method]
        mean = lambda k: np.mean([x[k] for x in r])  # noqa: E731
        sem = lambda k: np.std([x[k] for x in r]) / np.sqrt(len(r))  # noqa: E731
        reached = sum(x["reached"] for x in r) / sum(x["targets"] for x in r)
        print(f"{method:7} {len(r):5d} {mean('drift_m'):5.2f}+-{sem('drift_m'):.2f} {mean('found'):6.0%} "
              f"{mean('accurate'):9.0%} {mean('explore_bumps'):11.1f}+-{sem('explore_bumps'):3.1f} "
              f"{reached:16.0%} {mean('errand_bumps'):8.1f}+-{sem('errand_bumps'):3.1f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--explore", type=float, default=180, help="seconds of exploring")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--targets", type=int, default=6)
    parser.add_argument("--methods", nargs="+", default=["touch", "sight", "match"],
                        help="touch, sight (laser), match (laser + careful scan matching), loose")
    parser.add_argument("--log", help="append each result as a JSON line to this file")
    parser.add_argument("--summary", help="just print averages from a --log file")
    args = parser.parse_args()
    if args.summary:
        summarize(args.summary)
        return
    torch.set_num_threads(2)
    panels = []
    for seed in args.seeds:
        print(f"Room seed {seed}, exploring {args.explore:.0f} s:")
        for method in args.methods:
            ball, _, targets, result = run(method, seed, args.explore, args.targets)
            if args.log:
                with open(args.log, "a") as f:
                    f.write(json.dumps(result) + "\n")
            if seed == args.seeds[0]:
                title = {"touch": "By touch", "sight": "By laser", "match": "By laser + careful matching",
                         "loose": "By laser + eager matching"}[method]
                panels.append((title, ball, targets))
    out = Path("outputs") / "scan_map.png"
    out.parent.mkdir(exist_ok=True)
    draw(panels, out)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
