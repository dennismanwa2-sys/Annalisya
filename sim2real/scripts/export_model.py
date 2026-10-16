"""Interactive 3D model of the ball and everything in it (for presenting).

    python -m scripts.export_model

Turns the frame from scripts/make_frame.py (printed parts + stand-ins for the
bought parts) into hardware/print/ball_model.html: open it in a browser (needs
internet for the 3D library). Turn it, zoom, pull the parts apart, cut the ball
open, steer the pendulum, click a part to see what it is. The page itself is
hardware/print/viewer_template.html. Rerun after changing make_frame.py.
"""

import base64
import json

import numpy as np

from scripts.make_frame import (door_bearing, driver_cover, feather_cover, hub, motor_shaft,
                                pendulum_bottom, pendulum_parts, pendulum_top, yoke, yoke_parts)

# name -> (group, explode offset in mm at full explode)
# group: "yoke" swings with the drive; "pendulum" also swings with the steering;
# "shell" turns with the ball.
LAYOUT = {
    "yoke": ("yoke", (0, 0, 0)),
    "pendulum top": ("pendulum", (0, 0, -40)),
    "pendulum bottom": ("pendulum", (0, 0, -80)),
    "feather cover": ("yoke", (-80, 0, 25)),
    "driver cover": ("yoke", (-70, 0, -25)),
    "motor hub": ("shell", (0, -75, 0)),
    "door hub": ("shell", (0, 75, 0)),
    "motor": ("yoke", (0, -40, 0)),
    "motor shaft": ("yoke", (0, -40, 0)),
    "servo": ("yoke", (30, 0, 0)),
    "feather + plugs": ("yoke", (-45, 0, 15)),
    "motor driver": ("yoke", (-45, 0, -10)),
    "door pin": ("yoke", (0, 30, 0)),
    "door bearing": ("shell", (0, 52, 0)),
    "steer pin": ("pendulum", (-45, 0, 0)),
    "battery": ("pendulum", (0, -75, -62)),
    "quarters": ("pendulum", (0, 0, -125)),
    "BNO085": ("pendulum", (0, 0, -15)),
    "laser": ("pendulum", (35, 0, -80)),
    "horn": ("pendulum", (15, 0, -20)),
    "rear bearing": ("pendulum", (-25, 0, -40)),
}


def pack(m):
    mesh = m.to_mesh()
    v = np.asarray(mesh.vert_properties)[:, :3].astype(np.float32)
    t = np.asarray(mesh.tri_verts).astype(np.uint32)
    return {"v": base64.b64encode(v.tobytes()).decode(), "t": base64.b64encode(t.tobytes()).decode()}


def main():
    solids = {"yoke": yoke(), "pendulum top": pendulum_top(), "pendulum bottom": pendulum_bottom(), "motor hub": hub(False), "door hub": hub(True),
              "feather cover": feather_cover(), "driver cover": driver_cover(),
              **yoke_parts(), **pendulum_parts(), "door bearing": door_bearing(), "motor shaft": motor_shaft()}
    out = {name: {"group": LAYOUT[name][0], "explode": LAYOUT[name][1], **pack(m)}
           for name, m in solids.items()}
    page = open("hardware/print/viewer_template.html", encoding="utf-8").read()
    path = "hardware/print/ball_model.html"
    with open(path, "w", encoding="utf-8") as f:
        f.write(page.replace("__MODEL__", json.dumps(out)))
    print(f"Saved {path} ({len(out)} parts)")


if __name__ == "__main__":
    main()
