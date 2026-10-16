"""The first thing to 3D print: a small fit-test card for the ball's real parts.

Run from the sim2real folder:
    python -m scripts.make_fit_test

Writes hardware/print/fit_test.stl. Printers make holes a little smaller and
pegs a little bigger than designed, by an amount that depends on the printer.
Each row tries one part at 4 sizes, smallest on the left (one notch on the
card's edge marks the left end). Push the real part into each hole and tell
Claude which one fits best; the frame then uses those sizes.

    row 1: 693ZZ bearing (8 mm), press fit      8.0  8.1  8.2  8.3 mm
    row 2: 3 mm dowel pin (axle)                3.0  3.1  3.2  3.3 mm
    row 3: N20 motor shaft (3 mm, D-shaped)     +0.0 +0.1 +0.2 +0.3 mm
    row 4: M3 screw, self-tapping / loose       2.6  2.8  3.2  3.4 mm
    row 5: M2 screw, self-tapping / loose       1.7  1.9  2.2  2.4 mm
    side:  MG90S servo pocket (22.8 x 12.2)     +0.2 and +0.4 mm
"""

from pathlib import Path

import numpy as np
from manifold3d import CrossSection, Manifold

THICK = 4.0           # card thickness (mm) = bearing width
COLS = (12, 24, 36, 48)
OUT = Path("hardware/print/fit_test.stl")


def cylinder(d, x, y):
    return Manifold.cylinder(THICK + 2, d / 2, d / 2, circular_segments=96).translate((x, y, -1))


def d_hole(extra, x, y):
    """N20 shaft: 3 mm round with a flat at 2.5 mm."""
    d = 3.0 + extra
    circle = CrossSection.circle(d / 2, 96)
    keep = CrossSection.square((d, 2.5 + extra), center=True).translate((0, -(d - (2.5 + extra)) / 2))
    return Manifold.extrude(circle ^ keep, THICK + 2).translate((x, y, -1))


def box(w, h, x, y):
    return Manifold.cube((w, h, THICK + 2), center=True).translate((x, y, THICK / 2))


def main():
    width, height = 92.0, 66.0
    card = Manifold.cube((width, height, THICK)).translate((0, 0, 0))
    rows = [(58, "bearing", (8.0, 8.1, 8.2, 8.3)), (46, "pin", (3.0, 3.1, 3.2, 3.3)),
            (34, "shaft", (0.0, 0.1, 0.2, 0.3)), (22, "m3", (2.6, 2.8, 3.2, 3.4)),
            (10, "m2", (1.7, 1.9, 2.2, 2.4))]
    holes = []
    for y, kind, sizes in rows:
        for x, s in zip(COLS, sizes):
            holes.append(d_hole(s, x, y) if kind == "shaft" else cylinder(s, x, y))
    # Servo pockets (through), on the right side, stacked.
    holes.append(box(22.8 + 0.2, 12.2 + 0.2, 72, 47))
    holes.append(box(22.8 + 0.4, 12.2 + 0.4, 72, 22))
    # One notch on the left edge (smallest sizes are on that side), two on the
    # right edge next to the looser servo pocket.
    holes.append(box(2, 4, 0, height / 2))
    holes += [box(2, 3, width, 20), box(2, 3, width, 25)]
    part = card - Manifold.batch_boolean(holes, __import__("manifold3d").OpType.Add)

    mesh = part.to_mesh()
    verts = np.asarray(mesh.vert_properties)[:, :3]
    tris = np.asarray(mesh.tri_verts)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "wb") as f:  # binary STL
        f.write(b"fit test card".ljust(80, b" "))
        f.write(np.uint32(len(tris)).tobytes())
        record = np.zeros(len(tris), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
        v = verts[tris]
        n = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])
        record["n"] = n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-12)
        record["v"] = v
        f.write(record.tobytes())
    print(f"Saved {OUT}: {width:.0f} x {height:.0f} x {THICK:.0f} mm, {len(tris)} triangles, "
          f"volume {part.volume() / 1000:.1f} cm^3")


if __name__ == "__main__":
    main()
