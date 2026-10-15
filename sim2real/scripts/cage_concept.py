"""Concept picture of the outdoor cage: a soccer-ball frame ~1 inch outside the
hamster ball, with foam pads on the 12 pentagons and open hexagon windows.

    python -m scripts.cage_concept

Saves hardware/cage_concept.png and prints rough sizes and weight.
"""

import itertools

import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

SHELL_OUTER_R = 90.0             # 176 mm inside + ~2 mm wall
GAP = 25.4                       # 1 inch between the shell and the cage
CAGE_R = SHELL_OUTER_R + GAP     # middle of the struts
STRUT = 4.5                      # mm, square-ish strut
PETG = 1.27                      # g/cm^3


def truncated_icosahedron():
    """60 unit vectors, the 90 edges, and the 12 pentagons / 20 hexagons."""
    p = (1 + 5 ** 0.5) / 2
    ico = []
    for a, b in itertools.product((-1, 1), repeat=2):
        ico += [(0, a, b * p), (a, b * p, 0), (b * p, 0, a)]
    ico = np.array(ico, float)
    edge = min(np.linalg.norm(u - v) for u, v in itertools.combinations(ico, 2))
    ico_edges = [(i, j) for i, j in itertools.combinations(range(12), 2)
                 if abs(np.linalg.norm(ico[i] - ico[j]) - edge) < 1e-6]
    verts = []
    for i, j in ico_edges:
        verts += [ico[i] + (ico[j] - ico[i]) / 3, ico[i] + 2 * (ico[j] - ico[i]) / 3]
    verts = np.array(verts)
    verts /= np.linalg.norm(verts, axis=1, keepdims=True)
    d = np.linalg.norm(verts[:, None] - verts[None], axis=2)
    short = np.min(d + np.eye(60) * 9)
    edges = [(i, j) for i, j in itertools.combinations(range(60), 2) if d[i, j] < short * 1.01]

    def ring(center, k):
        near = np.argsort(-verts @ center)[:k]
        c = center / np.linalg.norm(center)
        x = np.cross(c, [0.3, 0.5, 0.8]); x /= np.linalg.norm(x)
        y = np.cross(c, x)
        return sorted(near, key=lambda n: np.arctan2(verts[n] @ y, verts[n] @ x))
    pentagons = [ring(v, 5) for v in ico]
    faces = [(i, j, k) for i, j, k in itertools.combinations(range(12), 3)
             if all((a, b) in ico_edges for a, b in ((i, j), (i, k), (j, k)))]
    hexagons = [ring(ico[list(f)].sum(0), 6) for f in faces]
    return verts, edges, pentagons, hexagons


def arc(a, b, r, n=12):
    t = np.linspace(0, 1, n)[:, None]
    p = a * (1 - t) + b * t
    return r * p / np.linalg.norm(p, axis=1, keepdims=True)


def cap(verts, ring, r, n=6):
    """A face as small triangles pushed out onto the sphere."""
    c = verts[ring].mean(0)
    tris = []
    for a, b in zip(ring, ring[1:] + ring[:1]):
        for s in range(n):
            pts = [c + (verts[a] - c) * s / n + (verts[b] - verts[a]) * 0,
                   c + (verts[a] - c) * (s + 1) / n, c + (verts[b] - c) * (s + 1) / n,
                   c + (verts[b] - c) * s / n]
            pts = [r * q / np.linalg.norm(q) for q in pts]
            tris.append(pts)
    return tris


def main():
    verts, edges, pentagons, hexagons = truncated_icosahedron()
    strut_len = sum(np.sum(np.linalg.norm(np.diff(arc(verts[i], verts[j], CAGE_R), axis=0), axis=1))
                    for i, j in edges)
    grams = strut_len / 10 * (STRUT / 10) ** 2 * PETG
    print(f"cage: {2 * (CAGE_R + STRUT / 2):.0f} mm across (ball now {2 * SHELL_OUTER_R:.0f} mm), "
          f"{len(edges)} struts, {strut_len / 1000:.1f} m of strut, ~{grams:.0f} g of PETG (+ pads)")

    fig = plt.figure(figsize=(15, 7.5))
    ax = fig.add_subplot(1, 2, 1, projection="3d")
    u, v = np.mgrid[0:2 * np.pi:40j, 0:np.pi:20j]
    ax.plot_surface(SHELL_OUTER_R * np.cos(u) * np.sin(v), SHELL_OUTER_R * np.sin(u) * np.sin(v),
                    SHELL_OUTER_R * np.cos(v), color="#9cc9ee", alpha=0.25, linewidth=0)
    pads = []
    for ring in pentagons:
        pads += cap(verts, ring, CAGE_R + 6)
    ax.add_collection3d(Poly3DCollection(pads, facecolor="#2b2b2b", edgecolor="none", alpha=0.9))
    for i, j in edges:
        ax.plot(*arc(verts[i], verts[j], CAGE_R).T, color="#e8a33d", lw=2.2)
    lim = CAGE_R + 10
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_zlim(-lim, lim)
    ax.set_box_aspect((1, 1, 1)); ax.set_axis_off(); ax.view_init(18, 30)
    ax.set_title("Outdoor cage: orange = printed struts, black = foam pads (12 pentagons),\n"
                 "open hexagons = windows for air, the laser and the camera")

    ax = fig.add_subplot(1, 2, 2)
    ax.add_patch(plt.Circle((0, 0), SHELL_OUTER_R, fill=False, color="#5aa0d8", lw=2.5))
    ax.add_patch(plt.Circle((0, 0), CAGE_R, fill=False, color="#e8a33d", lw=STRUT * 1.3))
    ax.axhline(-CAGE_R - STRUT / 2, color="#7a5a3a", lw=3)
    for ang in np.radians([30, 150, 270]):
        a, b = SHELL_OUTER_R + 1, CAGE_R - STRUT / 2
        ax.plot([a * np.cos(ang), b * np.cos(ang)], [a * np.sin(ang), b * np.sin(ang)],
                color="#3a9a5a", lw=7, solid_capstyle="butt")
    ax.annotate("soft standoffs (TPU / rubber):\nhold the cage AND soak up hits", (88, 51),
                (25, 128), arrowprops=dict(arrowstyle="->"), fontsize=10)
    ax.annotate(f"1 inch gap", (0, SHELL_OUTER_R + GAP / 2), (-105, 128),
                arrowprops=dict(arrowstyle="->"), fontsize=10)
    ax.annotate("hamster ball (176 mm inside)", (-60, -65), (-150, -40), fontsize=10, color="#2f6fa8")
    ax.annotate(f"it now rolls on the cage: {2 * (CAGE_R + STRUT / 2):.0f} mm wheel", (0, -CAGE_R),
                (-120, -150), fontsize=10)
    ax.set_xlim(-160, 160); ax.set_ylim(-160, 160); ax.set_aspect("equal"); ax.axis("off")
    ax.set_title("Side cut: the cage is clamped around the shell, never glued or drilled")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig("hardware/cage_concept.png", dpi=90)
    print("Saved hardware/cage_concept.png")


if __name__ == "__main__":
    main()
