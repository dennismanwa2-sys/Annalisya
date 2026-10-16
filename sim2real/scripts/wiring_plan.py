"""Where each wire runs inside the ball, and how long to make it.

    python -m scripts.wiring_plan

Saves hardware/wiring_plan.png and prints the lengths (also in
hardware/wiring.md). Positions of pins and connectors on the boards are
approximate (a few mm): the lengths include slack, so they're safe to cut to.

Rule for anything going to the pendulum (battery, sensor cable): cross over
at the REAR steering pin. That's on the steering axis, where the wire barely
moves when the pendulum swings +-35 degrees; leave a small loop there.
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from scripts.make_frame import feather_cover, driver_cover, pendulum, yoke, yoke_parts, pendulum_parts  # noqa: E402
from scripts.render_parts import draw  # noqa: E402

PIVOT = (-37, 0, 0)  # just behind the rear steering pin
# name, color, waypoints (mm), extra slack (mm), what to use
WIRES = [
    ("Battery -> Feather battery plug", "#d62728",
     [(-31, 0, -46), (-37, 0, -37), PIVOT, (-28, 11, 2), (-26, 40, 6), (-10, 62, 12)], 50,
     "the battery's own lead + a JST-PH 2-pin extension if it's too short"),
    ("Feather STEMMA QT -> motor driver", "#1f77b4",
     [(-6, 52, 22), (-18, 12, 22), (-14, -12, 16)], 25, "Qwiic / STEMMA QT cable"),
    ("Motor driver -> BNO085 (pendulum)", "#17becf",
     [(-14, -12, 10), (-28, -12, 4), PIVOT, (-37, 0, -33), (-2, 0, -32)], 50, "Qwiic / STEMMA QT cable"),
    ("BNO085 -> laser (front plate)", "#9467bd",
     [(10, 0, -33), (30, 12, -34), (34, 15, -42)], 25, "Qwiic / STEMMA QT cable"),
    ("Encoder (4 wires) -> Feather 5, 6, 3V, GND", "#2ca02c",
     [(0, -40, 6), (-5, -40, 21), (-12, -12, 22), (-18, 12, 22), (-23, 36, 10)], 30,
     "the encoder's own wires, or jumpers onto them"),
    ("Motor power (2 wires) -> driver A terminals", "#8c564b",
     [(0, -40, -2), (-8, -39, 0)], 30, "the motor's own wires, shortened"),
    ("Servo -> Feather 9, BAT, GND", "#ff7f0e",
     [(-14, 6, -6), (-20, 12, 2), (-23, 40, 10)], 30,
     "the servo's own cable (coil the extra) + 3 short male-female jumpers"),
    ("Feather BAT, GND -> driver motor power (VM, GND)", "#e377c2",
     [(-23, 58, 10), (-24, 12, 4), (-10, -30, 2)], 30, "2 wires (red + black), soldered or jumpers"),
]


def length(points):
    p = np.array(points, float)
    return float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum())


def main():
    fig = plt.figure(figsize=(18, 9))
    rows = []
    for k, (elev, azim) in enumerate([(20, -125), (25, 145)]):
        ax = fig.add_subplot(1, 2, k + 1, projection="3d")
        draw(ax, yoke(), "#4a7fd6", alpha=0.18)
        draw(ax, pendulum(), "#e8a33d", alpha=0.18)
        draw(ax, feather_cover(), "#7fa8e8", alpha=0.08)
        draw(ax, driver_cover(), "#7fa8e8", alpha=0.08)
        for m in list(yoke_parts().values()) + list(pendulum_parts().values()):
            draw(ax, m, "#555555", alpha=0.25)
        for name, color, pts, slack, _ in WIRES:
            p = np.array(pts, float)
            ax.plot(p[:, 0], p[:, 1], p[:, 2], color=color, lw=3, label=name if k == 0 else None)
            ax.scatter(*p[[0, -1]].T, color=color, s=25)
        ax.scatter(*PIVOT, color="k", s=60, marker="x")
        ax.text(*PIVOT, "  rear pin: cross here,\n  small loop", fontsize=9)
        ax.set_xlim(-60, 60); ax.set_ylim(-80, 80); ax.set_zlim(-70, 50)
        ax.set_box_aspect((120, 160, 120)); ax.view_init(elev=elev, azim=azim)
        ax.set_xlabel("x forward"); ax.set_ylabel("y to the door"); ax.set_zlabel("z up")
        ax.tick_params(labelsize=6)
    fig.legend(loc="lower center", ncol=2, fontsize=10)
    fig.suptitle("Wiring inside the ball (blue = yoke, orange = pendulum, gray = parts)", fontsize=14)
    fig.tight_layout(rect=(0, 0.12, 1, 0.96))
    fig.savefig("hardware/wiring_plan.png", dpi=75)
    print(f"{'wire':48} {'path':>6} {'cut to':>7}  use")
    for name, _, pts, slack, use in WIRES:
        cut = int(np.ceil((length(pts) + slack) / 10) * 10)
        rows.append((name, length(pts), cut, use))
        print(f"{name:48} {length(pts):5.0f}mm {cut:5d}mm  {use}")
    print("Saved hardware/wiring_plan.png")
    return rows


if __name__ == "__main__":
    main()
