"""Mapping, step 3: explore a room by touch, then use the map to stop bumping.

Run from the sim2real folder (needs runs/goals_nolaser and runs/bump):
    python -m scripts.map_room
    python -m scripts.map_room --explore 300 --seed 3
    python -m scripts.map_room --empty       (no furniture: just the 4 x 4 m walls)
    python -m scripts.map_room --stage 3     (pushable objects too)

1. Explore: Roomba-style for --explore seconds, marking every bump on the map.
2. Errands: from the same start spot, visit the same target spots twice:
   without the map (straight at each target) and with it (planned paths).
   The score is how many times it really hit something, and how many targets
   it reached.
Saves outputs/bump_map.png: the map it built, with the real walls/objects.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from brain.bump_map import FREE, WALL
from tasks.mapping import Ball, explore, navigate
from worlds.stages import FURNITURE, HALF, OBJECTS


def object_positions(ball):
    robot = ball.env.unwrapped
    names = {robot.model.body(i).name for i in range(robot.model.nbody)}
    return {name: robot.data.body(name).xpos[:2].copy() for name in OBJECTS if name in names}


def to_furniture(p, furniture):
    """Distance from p to the nearest furniture surface (m)."""
    if not furniture:
        return np.inf
    return min(np.linalg.norm(np.maximum(np.abs(p - [x, y]) - [hx, hy], 0))
               for x, y, hx, hy in FURNITURE.values())


def pick_targets(rng, objects, furniture, n):
    """Random spots on the floor, clear of walls, furniture and objects (world frame)."""
    targets = []
    while len(targets) < n:
        p = rng.uniform(-HALF + 0.4, HALF - 0.4, size=2)
        if to_furniture(p, furniture) > 0.35 and \
                all(np.linalg.norm(p - o) > 0.45 for o in objects.values()) and \
                all(np.linalg.norm(p - t) > 0.8 for t in targets):
            targets.append(p)
    return targets


def errands(ball, targets_map, use_map):
    ball.start()
    reached, seconds = 0, 0.0
    for target in targets_map:
        ok, t = navigate(ball, target, use_map)
        reached += ok
        seconds += t
    return reached, ball.true_bumps, seconds


def wall_errors(ball, objects, furniture):
    """How far each map wall square is from a real wall, furniture or object surface (m)."""
    state = ball.map.state()
    c, s = np.cos(ball.start_heading), np.sin(ball.start_heading)
    errors = []
    for i, j in zip(*np.nonzero(state == WALL)):
        mx, my = ball.map.center(i, j)
        world = ball.start_pos + np.array([c * mx - s * my, s * mx + c * my])
        to_wall = min(abs(HALF - abs(world[0])), abs(HALF - abs(world[1])))
        to_object = min((abs(np.linalg.norm(world - o) - 0.07) for o in objects.values()),
                        default=np.inf)
        errors.append(min(to_wall, to_object, to_furniture(world, furniture)))
    return np.array(errors)


def draw(ball, objects, furniture, targets_map, out):
    state = ball.map.state()
    n, cell = ball.map.n, ball.map.cell
    extent = [(-ball.map.origin) * cell, (n - ball.map.origin) * cell] * 2
    image = np.full(state.shape, 0.75)
    image[state == FREE] = 1.0
    image[state == WALL] = 0.0
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.imshow(image.T, origin="lower", extent=extent, cmap="gray", vmin=0, vmax=1)
    # The real room, in the map's frame.
    corners = [(-HALF, -HALF), (HALF, -HALF), (HALF, HALF), (-HALF, HALF), (-HALF, -HALF)]
    real = np.array([ball.to_map(c) for c in corners])
    ax.plot(*real.T, "-", color="tab:red", lw=1.5, label="real walls")
    for x, y, hx, hy in (FURNITURE.values() if furniture else []):
        box = [(x - hx, y - hy), (x + hx, y - hy), (x + hx, y + hy), (x - hx, y + hy), (x - hx, y - hy)]
        ax.plot(*np.array([ball.to_map(c) for c in box]).T, "-", color="tab:red", lw=1.5)
    for name, pos in objects.items():
        ax.add_patch(plt.Circle(ball.to_map(pos), 0.07, fill=False, color="tab:red"))
    for t in targets_map:
        ax.plot(*t, "*", color="tab:blue", ms=12)
    ax.plot(0, 0, "o", color="tab:green", ms=8, label="start")
    lim = HALF * 1.6 + 0.3
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_title("Map built by touch: black = bumped, white = rolled over, gray = unknown\n"
                 "red = the real room, blue stars = errand targets")
    ax.legend(loc="upper right")
    fig.savefig(out, dpi=110)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--explore", type=float, default=180, help="seconds of exploring")
    parser.add_argument("--targets", type=int, default=6)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--stage", type=int, default=2)
    parser.add_argument("--empty", action="store_true", help="no furniture")
    args = parser.parse_args()
    torch.set_num_threads(2)
    rng = np.random.default_rng(args.seed)

    furniture = not args.empty
    ball = Ball(stage=args.stage, seed=args.seed, furniture=furniture)
    ball.start()
    objects = object_positions(ball)
    sensed = explore(ball, args.explore, rng)
    drift = np.linalg.norm(ball.true_map_position() - [ball.odometry.x, ball.odometry.y])
    print(f"Explored {args.explore:.0f} s: position estimate {drift:.2f} m off at the end; felt {sensed} bumps "
          f"(really hit something {ball.true_bumps} times)")
    errors = wall_errors(ball, objects, furniture)
    print(f"  map has {len(errors)} wall squares; {np.mean(errors < 0.15):.0%} within 15 cm "
          f"of a real wall/object (median {np.median(errors) * 100:.0f} cm off)")

    targets = [ball.to_map(p) for p in pick_targets(rng, objects, furniture, args.targets)]
    print(f"Errands: {args.targets} target spots, same start, up to 30 s each")
    for use_map in (False, True):
        reached, bumps, seconds = errands(ball, targets, use_map)
        print(f"  {'with map   ' if use_map else 'without map'}: reached {reached}/{len(targets)}, "
              f"hit something {bumps} times, {seconds:.0f} s total")

    out = Path("outputs") / "bump_map.png"
    out.parent.mkdir(exist_ok=True)
    draw(ball, objects, furniture, targets, out)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
