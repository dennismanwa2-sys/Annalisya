"""Pictures of the printed parts, in 3D (for looking at, not for printing).

    python -m scripts.render_parts

Saves hardware/print/parts_3d.png (each part on its own) and
hardware/print/assembly_3d.png (everything together inside the ball).
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from mpl_toolkits.mplot3d.art3d import Poly3DCollection  # noqa: E402

from scripts.make_frame import (SHELL_INNER_R, door_bearing, driver_cover, feather_cover, hub,  # noqa: E402
                                motor_shaft, pendulum, pendulum_bottom, pendulum_parts, pendulum_top,
                                yoke, yoke_parts)

LIGHT = np.array([0.4, -0.6, 0.7]) / np.linalg.norm([0.4, -0.6, 0.7])


def draw(ax, m, color, alpha=1.0):
    mesh = m.to_mesh()
    tris = np.asarray(mesh.vert_properties)[:, :3][np.asarray(mesh.tri_verts)]
    n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    shade = 0.35 + 0.65 * np.clip(n @ LIGHT, 0, 1)
    rgb = np.array(matplotlib.colors.to_rgb(color))
    faces = Poly3DCollection(tris, facecolors=np.clip(shade[:, None] * rgb, 0, 1), alpha=alpha,
                             edgecolor="none")
    ax.add_collection3d(faces)
    return tris.reshape(-1, 3)


def frame_axes(ax, points, title):
    lo, hi = points.min(axis=0), points.max(axis=0)
    mid, half = (lo + hi) / 2, (hi - lo).max() / 2 * 1.05
    ax.set_xlim(mid[0] - half, mid[0] + half)
    ax.set_ylim(mid[1] - half, mid[1] + half)
    ax.set_zlim(mid[2] - half, mid[2] + half)
    ax.set_box_aspect((1, 1, 1))
    ax.set_title(title, fontsize=11)
    ax.set_xlabel("x forward (mm)", fontsize=7)
    ax.set_ylabel("y to the door", fontsize=7)
    ax.set_zlabel("z up", fontsize=7)
    ax.tick_params(labelsize=6)


def main():
    parts = [
        ("Yoke: hangs on the axle\n(motor sleeve, servo pocket, Feather + driver on its back)", yoke(), "#4a7fd6"),
        ("Pendulum, 2 parts (top lifted off): screwed together\n(top: deck + arms; bottom: coin wells, battery bay, laser plate)",
         pendulum_top().translate((0, 0, 30)) + pendulum_bottom(), "#e8a33d"),
        ("Motor hub: glued + 3 screws inside the shell\n(D-shaft hole, set screw from below)", hub(False), "#8a8a8a"),
        ("Door hub: glued + 3 screws inside the lid\n(holds the 693ZZ bearing)", hub(True), "#8a8a8a"),
        ("Feather cover: hooks on the yoke, 2 screws\n(open ends for the USB and wires)", feather_cover(), "#7fa8e8"),
        ("Motor driver cover: hooks on the yoke\n(held by the driver's zip ties)", driver_cover(), "#7fa8e8"),
    ]
    fig = plt.figure(figsize=(24, 14))
    for i, (title, m, color) in enumerate(parts):
        ax = fig.add_subplot(2, 3, i + 1, projection="3d")
        pts = draw(ax, m, color)
        ax.view_init(elev=22, azim={0: -60, 1: -60, 2: -30, 3: 150, 4: 210, 5: 210}[i])
        frame_axes(ax, pts, title)
    fig.tight_layout()
    fig.savefig("hardware/print/parts_3d.png", dpi=85)

    fig = plt.figure(figsize=(14, 7))
    for k, (elev, azim, title) in enumerate([(18, -55, "Assembled, front-left"),
                                              (18, 125, "Assembled, back-right (Feather side)")]):
        ax = fig.add_subplot(1, 2, k + 1, projection="3d")
        pts = [draw(ax, yoke(), "#4a7fd6"), draw(ax, pendulum(), "#e8a33d"),
               draw(ax, feather_cover(), "#7fa8e8"), draw(ax, driver_cover(), "#7fa8e8"),
               draw(ax, hub(False), "#8a8a8a"), draw(ax, hub(True), "#8a8a8a")]
        for m in list(yoke_parts().values()) + list(pendulum_parts().values()) + [door_bearing(), motor_shaft()]:
            pts.append(draw(ax, m, "#3a3a3a", alpha=0.55))
        u, v = np.mgrid[0:2 * np.pi:40j, 0:np.pi:20j]
        r = SHELL_INNER_R
        ax.plot_wireframe(r * np.cos(u) * np.sin(v), r * np.sin(u) * np.sin(v), r * np.cos(v),
                          color="#7fb7e6", lw=0.3, alpha=0.4)
        ax.view_init(elev=elev, azim=azim)
        frame_axes(ax, np.concatenate(pts + [np.array([[-r, -r, -r], [r, r, r]])]), title)
    fig.suptitle("Blue = yoke, orange = pendulum, gray = hubs, dark = bought parts, light blue = the ball")
    fig.tight_layout()
    fig.savefig("hardware/print/assembly_3d.png", dpi=85)
    print("Saved hardware/print/parts_3d.png and assembly_3d.png")


if __name__ == "__main__":
    main()
