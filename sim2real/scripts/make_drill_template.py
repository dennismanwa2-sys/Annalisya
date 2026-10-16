"""Paper template for drilling the hub screw holes through the ball.

    python -m scripts.make_drill_template

Saves hardware/print/drill_template.pdf: print it at 100% ("Actual size", not
"Fit to page") and check the 50 mm ruler on the page with a real ruler.
Same pattern for both hubs (3 holes, 12 mm from the center, 120 degrees apart).
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from scripts.make_frame import HUB_PAD_D, HUB_SCREW_R  # noqa: E402

MM = 1 / 25.4  # inches per mm
PAGE = (8.5, 11.0)


def template(ax, cx, cy, title):
    """One template, centered at (cx, cy) mm on the page."""
    t = np.linspace(0, 2 * np.pi, 200)
    r_cut = HUB_PAD_D / 2 + 6
    ax.plot(cx + r_cut * np.cos(t), cy + r_cut * np.sin(t), "k--", lw=0.8)        # cut line
    ax.plot(cx + HUB_PAD_D / 2 * np.cos(t), cy + HUB_PAD_D / 2 * np.sin(t), color="0.5", lw=1)
    ax.plot([cx - 4, cx + 4], [cy, cy], "k", lw=0.8)                               # center cross
    ax.plot([cx, cx], [cy - 4, cy + 4], "k", lw=0.8)
    for a in np.radians([90, 210, 330]):
        x, y = cx + HUB_SCREW_R * np.cos(a), cy + HUB_SCREW_R * np.sin(a)
        ax.add_patch(plt.Circle((x, y), 1.1, fill=False, color="r", lw=1))
        ax.plot([x - 2.5, x + 2.5], [y, y], "r", lw=0.6)
        ax.plot([x, x], [y - 2.5, y + 2.5], "r", lw=0.6)
    ax.text(cx, cy + r_cut + 4, title, ha="center", fontsize=10, weight="bold")
    ax.text(cx, cy - r_cut - 5, "cut on the dashed line; cross on the pole's center dot;\n"
            "drill the 3 red crosses", ha="center", va="top", fontsize=7)


def main():
    fig = plt.figure(figsize=PAGE)
    ax = fig.add_axes([0, 0, 1, 1])
    w, h = PAGE[0] / MM, PAGE[1] / MM
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.text(w / 2, h - 18, "Ball hub drilling template", ha="center", fontsize=16, weight="bold")
    ax.text(w / 2, h - 26, "Print at 100% / Actual size. Check: the ruler below must measure exactly 50 mm.",
            ha="center", fontsize=9)
    x0, y0 = w / 2 - 25, h - 40                                                    # 50 mm check ruler
    ax.plot([x0, x0 + 50], [y0, y0], "k", lw=1.5)
    for i in range(0, 51, 10):
        ax.plot([x0 + i, x0 + i], [y0, y0 + (3 if i % 50 else 5)], "k", lw=1)
        ax.text(x0 + i, y0 + 6, str(i), ha="center", fontsize=6)
    ax.text(x0 + 52, y0, "mm", va="center", fontsize=7)
    template(ax, w / 4 + 5, h - 100, "MOTOR side (pole opposite the door)")
    template(ax, 3 * w / 4 - 5, h - 100, "DOOR side (center of the lid)")
    template(ax, w / 2, h - 175, "spare (practice on the extra ball half)")
    notes = ["How to drill (the ball's plastic cracks easily):",
             "1. Tape the template on, centered on the pole's center dot. Put masking tape under it too:",
             "   tape on the plastic helps stop cracks.",
             "2. Press a pushpin into each red cross to make a small dent, so the bit can't wander.",
             "3. Drill 3/32 inch (or 2.2-2.4 mm). SLOW speed, light pressure, hold a scrap of wood",
             "   inside behind the spot. Practice on the spare ball half first.",
             "4. Remove the tape. Put the hub inside and turn it until its 3 holes line up (look through,",
             "   or push a screw through each). Epoxy it in that spot; screws M2 x 6 from outside once set."]
    for i, line in enumerate(notes):
        ax.text(18, 38 - i * 4.2, line, fontsize=8, family="monospace")
    fig.savefig("hardware/print/drill_template.pdf")
    print("Saved hardware/print/drill_template.pdf (print at 100%)")


if __name__ == "__main__":
    main()
