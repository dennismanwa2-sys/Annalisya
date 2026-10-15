"""Outdoor cage (design B): a soccer-ball frame around the hamster ball.

Run from the sim2real folder:
    python -m scripts.make_cage
    python -m scripts.make_cage --shell-d 181.5     # after measuring the ball

Writes hardware/print/cage/: cage_half_a.stl, cage_half_b.stl (PETG; the same
part, one turned around, so either file printed twice works too), and
cage_pad.stl, cage_band.stl (TPU), cage_pin.stl (PETG), plus
cage_parts.png. Coordinates as in make_frame.py: x forward, y along the axle
(toward the door), z up, origin at the ball's center.

How it works:
  - 200 mm across (a half fits the 210 mm bed of the MK3S / MK4 with room
    for supports and brim). The ball now
    rolls on the cage, so the hamster ball itself never touches the ground.
  - Two halves meet at a seam that contains the axle. They are held by two TPU
    bands, one at each end of the axle (stretch over the T-posts, no tools).
    Those spots never touch the ground when driving straight. 4 small pins in
    the seam keep the halves lined up.
  - 6 of the 12 pentagon windows (3 per half) hold TPU pads, pressed in
    from outside: an outer flange sits in a recess so the outside stays round,
    an inner lip catches. Each pad's flat underside presses lightly on the
    hamster ball: the 6 pads hold the ball in the middle of the cage (in every
    direction) and soak up hits. The cage is light on purpose: the pendulum
    has to roll it (ball + pendulum weigh ~520 g; the cage adds ~150 g).
  - The other 6 pentagons and all 20 hexagons stay open: air, the laser and
    the camera look through them. (Pads fit any pentagon if you want more.)
  - The pentagons are placed so the seam never crosses one (pads stay whole).

Simulation check (Oct 15, best of several motor settings): plain ball
climbs ~10 degree slopes and reaches 0.5 m/s in 0.27 s; caged (200 mm, +140 g)
climbs ~6-7 degrees and needs 0.88 s. Fine on paths and pavement; long grass
and hills will be hard.

Print: halves in PETG, seam face down on the bed, organic (tree) supports for
the top of the dome. Pads and bands in TPU (95A): 2 perimeters, 15%
gyroid infill for squishy pads; 20-30 mm/s.
"""

import argparse
from pathlib import Path

import numpy as np
from manifold3d import Manifold, OpType

from scripts.cage_concept import truncated_icosahedron
from scripts.make_frame import save_stl

OUT = Path("hardware/print/cage")

SHELL_OUTER_D = 180.0      # MEASURE: string around the ball's middle, length / 3.1416
CAGE_R = 100.0             # outside of the cage (200 mm: fits the 210 mm bed, with room)
T = 4.0                    # strut depth (toward the center)
W = 4.0                    # strut width
BAND = 5.0                 # solid band on each side of the seam
SEAM = 0.15                # each half stops this far from the seam plane
FLANGE, FLANGE_T = 1.0, 1.5    # pad's outer flange: overhang, thickness (sits in a recess)
LIP, LIP_T = 1.0, 1.5          # pad's inner lip: overhang, thickness
PAD_CLEAR = 0.15
PRELOAD = 0.7              # pads press this far into the hamster ball
PIN_D, PIN_HOLE, PIN_DEPTH = 3.8, 4.1, 3.5
POST = dict(x=6.0, half_z=3.0, head_half_z=5.5, stem=5.0, head=2.0)
SEG = 180
PETG, TPU = 1.27, 1.21     # g/cm^3


def rotation_to_x(a):
    a = a / np.linalg.norm(a)
    b = np.array([1.0, 0, 0])
    v, c = np.cross(a, b), a @ b
    k = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + k + k @ k / (1 + c)


def about_x(t):
    c, s = np.cos(t), np.sin(t)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def pattern():
    """Soccer pattern turned so a pentagon faces +x (and -x): the seam (x = 0)
    then misses every pentagon, and the axle ends (+-y) sit 18 degrees from the
    nearest pentagons."""
    verts, edges, pents, hexes = truncated_icosahedron()
    centers = np.array([verts[r].mean(0) for r in pents])
    verts = verts @ rotation_to_x(centers[0]).T
    centers = np.array([verts[r].mean(0) for r in pents])
    near = [c for c in centers if 0.3 < c[0] / np.linalg.norm(c) < 0.6]
    psi = np.arctan2(near[0][2], near[0][1])
    verts = verts @ about_x(np.radians(18) - psi).T
    return verts, pents, hexes


def padded(verts, pents):
    """6 pentagons get pads: the one facing +x, two of its neighbors that aren't
    next to each other, and the same three on the other half."""
    c = [verts[r].mean(0) / np.linalg.norm(verts[r].mean(0)) for r in pents]
    first = int(np.argmax([v[0] for v in c]))
    ring = sorted((i for i in range(12) if 0.3 < c[i][0] < 0.6), key=lambda i: np.arctan2(c[i][2], c[i][1]))
    chosen = [first, ring[0], ring[2]]
    # Half B's pads = half A's turned 180 degrees around the axle (y), so the two
    # halves are the same part (the pattern has that symmetry).
    turned = [np.array([-c[i][0], c[i][1], -c[i][2]]) for i in chosen]
    chosen += [int(np.argmax([v @ t for v in c])) for t in turned]
    return chosen


def face_poly(verts, ring, offset):
    """Face polygon on the plane through its corners at radius CAGE_R, moved
    inward by `offset` mm (negative = outward)."""
    p = CAGE_R * verts[ring]
    c = p.mean(0)
    mids = (p + np.roll(p, -1, axis=0)) / 2
    r = np.linalg.norm(mids - c, axis=1).mean()
    return c + (p - c) * (r - offset) / r


def pyramid(poly, scale=1.3):
    return Manifold.hull_points([(0.0, 0.0, 0.0)] + [tuple(q * scale) for q in poly])


def ball(r):
    return Manifold.sphere(r, SEG)


def shell(r_out, r_in):
    return ball(r_out) - ball(r_in)


def box(x0, x1, y0, y1, z0, z1):
    return Manifold.cube((x1 - x0, y1 - y0, z1 - z0)).translate((x0, y0, z0))


def along(axis, length, d, center=True):
    """Cylinder along x / y / z."""
    c = Manifold.cylinder(length, d / 2, d / 2, 48)
    if center:
        c = c.translate((0, 0, -length / 2))
    return {"x": c.rotate((0, 90, 0)), "y": c.rotate((-90, 0, 0)), "z": c}[axis]


def posts(side):
    """T-posts at both ends of the axle for half `side` (+1 = A, -1 = B)."""
    p = POST
    out = []
    for end in (1, -1):
        y0, y1 = CAGE_R - 3, CAGE_R + p["stem"]
        stem = box(SEAM, p["x"], min(end * y0, end * y1), max(end * y0, end * y1), -p["half_z"], p["half_z"])
        h0, h1 = y1, y1 + p["head"]
        head = box(SEAM, p["x"], min(end * h0, end * h1), max(end * h0, end * h1),
                   -p["head_half_z"], p["head_half_z"])
        out += [stem, head]
    m = Manifold.batch_boolean(out, OpType.Add)
    return m if side > 0 else m.mirror((1, 0, 0))


def cage(verts, pents, hexes, marked=()):
    body = shell(CAGE_R, CAGE_R - T)
    slab = box(-BAND, BAND, -200, 200, -200, 200)
    windows = [pyramid(face_poly(verts, r, W / 2)) for r in pents + hexes]
    recess = shell(CAGE_R + 5, CAGE_R - FLANGE_T)
    windows += [pyramid(face_poly(verts, r, W / 2 - FLANGE - PAD_CLEAR)) ^ recess for r in pents]
    cut = Manifold.batch_boolean(windows, OpType.Add) - slab
    body = body - cut
    poles = along("y", 2 * CAGE_R + 10, 22) ^ shell(CAGE_R, CAGE_R - T)
    body = body + poles
    r_pin = CAGE_R - T / 2
    for a in np.radians([45, 135, 225, 315]):
        hole = along("x", 2 * PIN_DEPTH, PIN_HOLE).translate((0, r_pin * np.cos(a), r_pin * np.sin(a)))
        body = body - hole
    for i in marked:   # a small dimple on each corner of a window that gets a pad
        for k in range(5):
            v = verts[pents[i][k]]
            body = body - Manifold.sphere(1.4, 24).translate(tuple(v * (CAGE_R + 0.6)))
    return body


def halves(body):
    a = (body + posts(1)).trim_by_plane((1, 0, 0), SEAM)
    b = (body + posts(-1)).trim_by_plane((-1, 0, 0), SEAM)
    return a, b


def pad(verts, ring, shell_r):
    """TPU pad for the pentagon `ring`, built at its place on the cage. Its
    flat underside (it prints on it) presses on the hamster ball."""
    c = verts[ring].mean(0)
    c /= np.linalg.norm(c)
    core = pyramid(face_poly(verts, ring, W / 2 + PAD_CLEAR)) ^ shell(CAGE_R - FLANGE_T, CAGE_R - T - 1)
    flange = pyramid(face_poly(verts, ring, W / 2 - FLANGE)) ^ shell(CAGE_R, CAGE_R - FLANGE_T)
    lip_poly = face_poly(verts, ring, W / 2 - LIP)
    rim = min((q / np.linalg.norm(q)) @ c for q in lip_poly)          # cos of the lip's angle
    # Flat underside = the foot: presses PRELOAD into the ball, or a bit more if
    # the lip needs room (it must stay >= 1.2 mm thick at its rim).
    bottom = min(shell_r - PRELOAD, (CAGE_R - T) * rim - 1.2)
    squeeze = shell_r - bottom
    assert squeeze <= 2.0, f"the hamster ball is too big for this cage (pads squeeze {squeeze:.1f} mm)"
    lip = (pyramid(lip_poly) ^ ball(CAGE_R - T)).trim_by_plane(tuple(c), bottom)
    m = (core + flange + lip).trim_by_plane(tuple(c), bottom)
    return m, c, bottom


def to_pad_frame(m, c):
    """Turn a part built on the pentagon facing `c` so `c` points up (+z)."""
    r = rotation_to_x(c)                       # c -> +x
    r = np.array([[0, 0, -1], [0, 1, 0], [1, 0, 0]]) @ r   # +x -> +z
    return m.transform(np.hstack([r, np.zeros((3, 1))]).tolist())


def band():
    """TPU latch band: a loop around the two T-post stems (stretches ~6%)."""
    inner = (2 * POST["x"] - 0.5, 2 * POST["half_z"] - 0.5)
    wall, height, r = 2.5, 3.5, 1.0

    def rounded(w, h, rad):
        pts = [Manifold.cylinder(height, rad, rad, 32).translate((sx * (w / 2 - rad), sy * (h / 2 - rad), 0))
               for sx in (-1, 1) for sy in (-1, 1)]
        return Manifold.batch_hull(pts)
    return rounded(inner[0] + 2 * wall, inner[1] + 2 * wall, r + wall) - \
        rounded(inner[0], inner[1], r).translate((0, 0, -1)).scale((1, 1, 2))


def size(m):
    lo, hi = np.asarray(m.bounding_box()[:3]), np.asarray(m.bounding_box()[3:])
    return hi - lo


def main():
    global SHELL_OUTER_D
    parser = argparse.ArgumentParser()
    parser.add_argument("--shell-d", type=float, default=SHELL_OUTER_D,
                        help="outside diameter of the hamster ball (mm)")
    args = parser.parse_args()
    shell_r = args.shell_d / 2
    OUT.mkdir(parents=True, exist_ok=True)
    verts, pents, hexes = pattern()

    # Checks: pentagons (with their recess) clear of the seam band; feet long enough.
    worst = min(abs((q / np.linalg.norm(q))[0]) * CAGE_R
                for r in pents for q in face_poly(verts, r, W / 2 - FLANGE - PAD_CLEAR))
    assert worst > BAND + 1, f"a pentagon reaches the seam band ({worst:.1f} mm)"
    for end in (1, -1):
        pole = np.array([0, end, 0.0])
        nearest = max((verts[r].mean(0) / np.linalg.norm(verts[r].mean(0))) @ pole for r in pents)
        assert np.degrees(np.arccos(nearest)) > 25, "a pentagon is too close to the axle end"

    body = cage(verts, pents, hexes, padded(verts, pents))
    a, b = halves(body)
    pad_m, c, bottom = pad(verts, pents[0], shell_r)
    pad_flat = to_pad_frame(pad_m, c)

    # Print orientation: seam face down, long (axle) direction along the bed's 250 mm side.
    a_flat = a.rotate((0, -90, 0)).rotate((0, 0, 90))
    b_flat = b.rotate((0, 90, 0)).rotate((0, 0, 90))
    for name, m in [("cage_half_a", a_flat), ("cage_half_b", b_flat)]:
        s = size(m)
        assert s[0] <= 250 and s[1] <= 210 and s[2] <= 210, f"{name} too big for the bed: {s}"
        save_stl(m, OUT / f"{name}.stl")
        print(f"  {name}: {s[0]:.0f} x {s[1]:.0f} x {s[2]:.0f} mm, ~{m.volume() / 1000 * PETG:.0f} g PETG")
    save_stl(pad_flat, OUT / "cage_pad.stl")
    print(f"  cage_pad (x6): {size(pad_flat).round(0)} mm, ~{pad_flat.volume() / 1000 * TPU:.1f} g TPU solid")
    band_m = band()
    save_stl(band_m, OUT / "cage_band.stl")
    save_stl(Manifold.cylinder(2 * PIN_DEPTH - 0.4, PIN_D / 2, PIN_D / 2, 32), OUT / "cage_pin.stl")
    total = (a.volume() + b.volume()) / 1000 * PETG + 6 * pad_flat.volume() / 1000 * TPU * 0.3
    print(f"  whole cage ~{total:.0f} g; rolls on {2 * CAGE_R:.0f} mm (was {args.shell_d:.0f} mm); "
          f"gap to the ball {CAGE_R - T - shell_r:.1f} mm")
    print(f"Saved {OUT}/")
    return a, b, pad_m, verts, pents, padded(verts, pents), shell_r




def render(a, b, verts, pents, chosen, shell_r, out=OUT / "cage_parts.png"):
    """Pictures: the closed cage with pads, a half opened, one pad, a latch."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scripts.render_parts import draw, frame_axes

    pads = [pad(verts, pents[i], shell_r)[0] for i in chosen]
    hamster = Manifold.sphere(shell_r, 64)
    fig = plt.figure(figsize=(16, 12))

    ax = fig.add_subplot(2, 2, 1, projection="3d")
    pts = draw(ax, a, "#e8a33d")
    draw(ax, b, "#d58f2a")
    for m in pads:
        draw(ax, m, "#303030")
    draw(ax, hamster, "#9cc9ee", alpha=0.25)
    ax.view_init(20, 35)
    frame_axes(ax, pts, "Closed: orange = PETG halves, black = 6 TPU pads, blue = hamster ball")

    ax = fig.add_subplot(2, 2, 2, projection="3d")
    pts = draw(ax, a, "#e8a33d")
    draw(ax, b.translate((-150, 0, 0)), "#d58f2a")
    for i, m in zip(chosen, pads):
        c = verts[pents[i]].mean(0)
        draw(ax, m.translate((-150, 0, 0)) if c[0] < 0 else m, "#303030")
    draw(ax, hamster.translate((-75, 0, 0)), "#9cc9ee", alpha=0.25)
    pts = np.vstack([pts, pts - [150, 0, 0]])
    ax.view_init(25, -60)
    frame_axes(ax, pts, "Opened to clean: take off the 2 bands, pull the halves apart")

    ax = fig.add_subplot(2, 2, 3, projection="3d")
    p, c, _ = pad(verts, pents[chosen[0]], shell_r)
    pts = draw(ax, p, "#303030")
    near = a ^ box(80, 110, -45, 45, -45, 45)
    draw(ax, near, "#e8a33d", alpha=0.5)
    ax.view_init(10, -20)
    frame_axes(ax, pts, "Pad in its window: flange outside (in a recess), lip inside,\n"
                        "flat underside presses on the hamster ball")

    ax = fig.add_subplot(2, 2, 4)
    from matplotlib.patches import Rectangle, FancyBboxPatch
    x = np.linspace(-20, 20, 100)
    for r, col in [(CAGE_R, "#e8a33d"), (CAGE_R - T, "#e8a33d"), (shell_r, "#5aa0d8")]:
        ax.plot(x, np.sqrt(r ** 2 - x ** 2), color=col, lw=2)
    ax.axvline(0, color="gray", ls=":", lw=1)
    stem, head = POST["stem"], POST["head"]
    for sgn in (1, -1):
        x0 = SEAM if sgn > 0 else -POST["x"]
        ax.add_patch(Rectangle((x0, CAGE_R - 3), POST["x"] - SEAM, stem + 3, color="#e8a33d"))
        ax.add_patch(Rectangle((x0, CAGE_R + stem), POST["x"] - SEAM, head, color="#c27a1e"))
    ax.add_patch(FancyBboxPatch((-POST["x"] - 2.2, CAGE_R + 1.5), 2 * POST["x"] + 4.4, 3.5,
                                boxstyle="round,pad=0.2", fill=False, ec="#303030", lw=3))
    ax.annotate("TPU band: stretch it over both heads", (7.5, CAGE_R + 3), (9, CAGE_R + 13),
                arrowprops=dict(arrowstyle="->"), fontsize=10)
    ax.annotate("T-post on half A", (3, CAGE_R + stem + 1), (6, CAGE_R + 17), arrowprops=dict(arrowstyle="->"),
                fontsize=10)
    ax.annotate("T-post on half B", (-3, CAGE_R + stem + 1), (-19, CAGE_R + 17),
                arrowprops=dict(arrowstyle="->"), fontsize=10)
    ax.text(0.5, CAGE_R - 8, "seam", fontsize=9, color="gray")
    ax.text(-19, shell_r - 3, "hamster ball", fontsize=9, color="#2f6fa8")
    ax.text(-19, CAGE_R - T - 3, "cage", fontsize=9, color="#b0761d")
    ax.set_xlim(-20, 20); ax.set_ylim(shell_r - 6, CAGE_R + 20); ax.set_aspect("equal")
    ax.set_xlabel("mm"); ax.set_title("Latch at each end of the axle (side view, the head is wider than the band)")
    fig.tight_layout()
    fig.savefig(out, dpi=80)
    print(f"Saved {out}")


if __name__ == "__main__":
    render(*[x for i, x in enumerate(main()) if i != 2])
