"""The ball's insides, as 3D-printable parts (first draft, standard part sizes).

Run from the sim2real folder:
    python -m scripts.make_frame

Writes hardware/print/: yoke.stl, pendulum_top.stl, pendulum_bottom.stl, motor_hub.stl, door_hub.stl,
and frame_preview.png. It also checks that every part fits inside the ball and
that the pendulum can swing +/-35 degrees without hitting anything.

Coordinates (mm), origin at the ball's center, matching the simulation:
    x forward (the way it rolls), y toward the DOOR (the axle), z up.

How it works (same as bodies/pendulum_ball.py):
  - motor_hub is glued inside the shell at the pole opposite the door; the N20
    motor's shaft plugs into it. door_hub is glued inside the door lid and holds
    a 693ZZ bearing. The axle is the line between them.
  - yoke hangs on that axle: it holds the motor (whose shaft turns the shell),
    a dowel pin into the door bearing, the steering servo, the Feather (USB-C
    facing the door, so you can charge and update code with the lid off) and
    the motor driver.
  - pendulum hangs from the servo's horn in front and a pin + bearing behind,
    so the servo only has to turn it, not carry it. It holds the battery, the
    BNO085 (flat, x arrow forward), the laser (low, beside the seam) and
    24 quarters of ballast. Steering = the servo swinging it left/right.

Everything marked MEASURE is a standard size that should be checked with
calipers (or set from the fit-test card) before printing.
"""

from pathlib import Path

import numpy as np
from manifold3d import CrossSection, Manifold

OUT = Path("hardware/print")

# ---- the ball ----
SHELL_INNER_R = 88.0        # 176 mm inside diameter
CLEAR_R = 83.0              # everything that moves stays inside this

# ---- fits (from the fit-test card) ----
BEARING_PRESS = 8.1         # 693ZZ outer, press fit            fit test: hole 2 (Oct 9)
PIN_PRESS = 3.1             # 3 mm dowel pin, press fit         fit test: hole 2 (3.2 = turns freely)
SHAFT_EXTRA = 0.1           # N20 D-shaft hole oversize         MEASURE: fit test row 3
M2_CLEAR = 2.4              # M2 screw passes through (fit test: 2.2 slides through)
M2_TAP = 1.9                # M2 screws bite into this          fit test: hole 2 (2.2 = slides through)
SERVO_TOL = 0.4             # servo pocket oversize             fit test: +0.4 pocket fits
MOTOR_TOL = 0.3

# ---- parts (standard sizes) ----
SERVO_L, SERVO_W = 22.8, 12.2     # MG90S body                  MEASURE
SERVO_SHAFT_FROM_END = 6.0        # shaft center to near end    measured: 16 to the far end
SERVO_TAB_TO_BASE = 17.0          # tab underside to bottom     measured 17 (Oct 12)
SERVO_TAB_TO_HORN = 16.0          # tab underside to horn face  measured 16 (horn on)
SERVO_HOLE_SPACING = 27.4         # tab screw holes             ears 31.5-32 tip to tip; slotted 26.4-28.4
HORN_LEN, HORN_W = 36.5, 6.5      # cross horn, long arms       measured 3.5-3.6 cm (photo, Oct 12)
HORN_SHORT, HORN_SHORT_W = 18.5, 5.0   # cross horn, short arms  measured 1.8 cm
MOTOR_W, MOTOR_H = 12.0, 10.0     # N20 gearbox/can             MEASURE
MOTOR_LEN = 34.0                  # gearbox + motor + encoder   MEASURE
SHAFT_D, SHAFT_FLAT = 3.0, 2.5    # N20 D-shaft                 MEASURE
SHAFT_LEN = 10.0                  #                             MEASURE
COIN_D, COINS_PER_WELL = 24.26 + 0.5, 6   # US quarters (5.67 g, 1.75 mm)
FEATHER = (50.8, 22.9)            # Adafruit Feather ESP32-S3
DRIVER = (25.4, 25.4)             # SparkFun Qwiic motor driver
BATTERY = (61.0, 37.0, 7.0)       # measured 61 x 37 x 7 mm (Oct 14), 2 Ah
BNO = (25.4, 17.8)                # Adafruit BNO085
LASER = (25.4, 17.8)              # Adafruit VL53L0X
LASER_Y, LASER_Z = 15.0, -45.0    # beside the seam, ~4.5 cm below center (your test)

# ---- layout (derived) ----
TAB_X = 0.0                               # servo tab underside = spine front face
HORN_FACE_X = TAB_X + SERVO_TAB_TO_HORN   # pendulum front arm meets the horn here
SERVO_BASE_X = TAB_X - SERVO_TAB_TO_BASE
SERVO_Z0 = -SERVO_SHAFT_FROM_END          # servo body z range (shaft on the x axis)
SERVO_Z1 = SERVO_L - SERVO_SHAFT_FROM_END
SPINE_X = (-4.0, 0.0)
GEARBOX_Y = -74.0                         # gearbox face (shaft points to -y)
MOTOR_HUB_Y = GEARBOX_Y - 2.0             # hub boss face
DOOR_HUB_Y = 74.0                         # door hub boss face (bearing starts here)


# ---------- shape helpers ----------
def box(x0, x1, y0, y1, z0, z1):
    return Manifold.cube((x1 - x0, y1 - y0, z1 - z0)).translate((x0, y0, z0))


def cyl_x(d, x0, x1, y=0.0, z=0.0, seg=64):
    return Manifold.cylinder(x1 - x0, d / 2, d / 2, seg).rotate((0, 90, 0)).translate((x0, y, z))


def cyl_y(d, y0, y1, x=0.0, z=0.0, seg=64):
    return Manifold.cylinder(y1 - y0, d / 2, d / 2, seg).rotate((-90, 0, 0)).translate((x, y0, z))


def cyl_z(d, z0, z1, x=0.0, y=0.0, seg=64):
    return Manifold.cylinder(z1 - z0, d / 2, d / 2, seg).translate((x, y, z0))


def slot_x(d, x0, x1, z, half):
    """A hole along x, stretched up and down by +-half (z), for screws whose
    exact spot isn't known."""
    return cyl_x(d, x0, x1, 0, z - half) + cyl_x(d, x0, x1, 0, z + half) + box(x0, x1, -d / 2, d / 2, z - half, z + half)


def horn_shape(x0, x1):
    """The cross-shaped servo horn: long arms up/down, short arms sideways."""
    return (box(x0, x1, -HORN_W / 2, HORN_W / 2, -HORN_LEN / 2, HORN_LEN / 2)
            + box(x0, x1, -HORN_SHORT / 2, HORN_SHORT / 2, -HORN_SHORT_W / 2, HORN_SHORT_W / 2))


def d_shaft_y(y0, y1):
    """N20 D-shaft hole along y."""
    d, flat = SHAFT_D + SHAFT_EXTRA, SHAFT_FLAT + SHAFT_EXTRA
    shape = CrossSection.circle(d / 2, 64) ^ CrossSection.square((d, flat), True).translate((0, (flat - d) / 2))
    return Manifold.extrude(shape, y1 - y0).rotate((-90, 0, 0)).translate((0, y0, 0))


def union(parts):
    out = parts[0]
    for p in parts[1:]:
        out = out + p
    return out


# ---------- the printed parts ----------
def yoke():
    sx0, sx1 = SPINE_X
    body = union([
        box(sx0, sx1, -50, 64, -8, 20),            # spine
        box(sx0, sx1, -12, 12, -12, -8),           # down to the lower servo screw
        box(sx0, sx1, 12, 64, 20, 33),             # Feather area
        # motor sleeve, with a lip the gearbox stops against
        box(-MOTOR_W / 2 - 2.6, MOTOR_W / 2 + 2.6, GEARBOX_Y - 1, GEARBOX_Y + MOTOR_LEN,
            -MOTOR_H / 2 - 2.6, MOTOR_H / 2 + 2.6),
        box(-4, 6, 60, 72, -6, 6),                 # door pin block
        # rear bearing bracket: two walls beside the servo + a plate behind it
        box(-27, sx0, 7, 10, -8, 8), box(-27, sx0, -10, -7, -8, 8),
        box(-27, -19, -10, 10, -8, 8),
    ])
    holes = [
        # motor pocket (open at the encoder end) and shaft hole through the lip
        box(-(MOTOR_W + MOTOR_TOL) / 2, (MOTOR_W + MOTOR_TOL) / 2, GEARBOX_Y,
            GEARBOX_Y + MOTOR_LEN + 5, -(MOTOR_H + MOTOR_TOL) / 2, (MOTOR_H + MOTOR_TOL) / 2),
        cyl_y(6.5, GEARBOX_Y - 2, GEARBOX_Y + 1),
        # servo pocket through the spine and its two tab screw holes
        box(SERVO_BASE_X - 1, sx1 + 1, -(SERVO_W + SERVO_TOL) / 2, (SERVO_W + SERVO_TOL) / 2,
            SERVO_Z0 - SERVO_TOL / 2, SERVO_Z1 + SERVO_TOL / 2),
        # (short slots: the spacing was measured with a ruler, 26-27 mm)
        *[slot_x(M2_TAP, sx0 - 1, sx1 + 1, (SERVO_Z0 + SERVO_Z1) / 2 + s * SERVO_HOLE_SPACING / 2, 1.0)
          for s in (-1, 1)],
        # pins: door pin (pressed 10 mm, sticks out 10 toward the door bearing) and
        # the rear steering pin (pushed in from behind, through the pendulum's bearing)
        cyl_y(PIN_PRESS, 62, 73),
        cyl_x(PIN_PRESS, -28, -19),
        # window in the motor sleeve: a zip tie around the sleeve presses on the
        # motor through it, so the motor can't slide back out
        box(-4, 4, GEARBOX_Y + 16, GEARBOX_Y + 22, MOTOR_H / 2 - 1, MOTOR_H / 2 + 4),
        # zip-tie slots for the Feather and the motor driver (3 x 1.5 mm)
        box(sx0 - 1, sx1 + 1, 30, 33, 6, 7.5), box(sx0 - 1, sx1 + 1, 30, 33, 32, 34),
        box(sx0 - 1, sx1 + 1, -27, -24, -9, -7.5), box(sx0 - 1, sx1 + 1, -27, -24, 19.5, 21),
        # screw holes for the Feather cover's two tabs
        *[cyl_x(M2_TAP, sx0 - 1, sx1 + 1, y, z) for y, z in FEATHER_COVER_SCREWS],
    ]
    return body - union(holes)


# The pendulum prints as TWO parts, screwed together (4 x M2x8 from the top):
#   bottom: ballast base with the coin wells, battery bay, laser plate
#   top:    deck (BNO085 on it) with the two arms that hang it from the servo
# Each prints flat with no supports, and taking the top off gives easy access
# to the battery and the coins. Nothing thinner than 4 mm carries load.
BASE_Z = -55.0                            # top of the ballast base (coins below)
DECK_Z = BASE_Z + BATTERY[2] + 1.0        # deck underside: battery + 1 mm
BASE_X = (-33.0, 34.0)
BASE_Y = 27.0
BATTERY_X = (-31.0, 31.0)                 # bay: battery 61 mm + 1
BAY_Y = BATTERY[1] / 2 + 0.75             # bay: battery 37 mm + 1.5
PENDULUM_SCREWS = [(-30.75, 22.75), (-30.75, -22.75), (31.0, 22.75), (31.0, -22.75)]
LASER_X = BASE_X[1]                       # laser plate's back face


def pendulum_bottom():
    sy = BAY_Y
    body = union([
        box(BASE_X[0], BASE_X[1], -BASE_Y, BASE_Y, -68, BASE_Z),      # ballast base
        # corner posts carrying the deck, with the screw holes; they and the
        # middle posts also box the battery in side to side (centered: its
        # weight mustn't pull the ball over). All clear of the coin wells, so
        # the coins drop straight in.
        *[box(x - 2.25 if x < 0 else x - 2.5, x + 2.25 if x < 0 else x + 2.5,
              sy if y > 0 else -BASE_Y + 0.5, BASE_Y - 0.5 if y > 0 else -sy, BASE_Z, DECK_Z)
          for x, y in PENDULUM_SCREWS],
        box(-4.4, 1.4, sy, BASE_Y - 0.5, BASE_Z, DECK_Z), box(-4.4, 1.4, -BASE_Y + 0.5, -sy, BASE_Z, DECK_Z),
        # end stops (gap in the middle for the battery wire)
        *[box(x0, x1, y0, y1, BASE_Z, BASE_Z + 5) for x0, x1 in ((BASE_X[0], BATTERY_X[0]),
                                                                 (BATTERY_X[1], BASE_X[1]))
          for y0, y1 in ((-12, -6), (6, 12))],
        box(LASER_X, LASER_X + 2.5, LASER_Y - 14, LASER_Y + 14, -68, DECK_Z),   # laser plate
    ])
    wells = [cyl_z(COIN_D, BASE_Z - COINS_PER_WELL * 1.75 - 0.5, BASE_Z + 1, x, y)
             for x in (-17, 14) for y in (-13.2, 13.2)]
    screws = [cyl_z(M2_TAP, DECK_Z - 8, DECK_Z + 0.1, x, y) for x, y in PENDULUM_SCREWS]
    return body - union(wells + screws)


def pendulum_top():
    body = union([
        box(BASE_X[0] - 2, BASE_X[1], -BASE_Y + 0.5, BASE_Y - 0.5, DECK_Z, DECK_Z + 2.5),  # deck
        box(HORN_FACE_X - 1.6, HORN_FACE_X + 3.4, -12, 12, DECK_Z, HORN_LEN / 2 + 1.5),   # front arm
        box(-36, -31, -10, 10, DECK_Z, 7),                                                # rear arm
        # ribs where the arms meet the deck (everything hangs from these joints)
        box(HORN_FACE_X + 3.4, HORN_FACE_X + 8.4, -12, 12, DECK_Z + 2.5, DECK_Z + 5.5),
        box(HORN_FACE_X + 3.4, HORN_FACE_X + 5.9, -12, 12, DECK_Z + 5.5, DECK_Z + 9),
        box(-31, -26, -10, 10, DECK_Z + 2.5, DECK_Z + 5.5),
        box(-31, -28.5, -10, 10, DECK_Z + 5.5, DECK_Z + 9),
    ])
    holes = [
        # horn: a cross-shaped recess (it can't turn in it), a hole for the
        # hub/screwdriver, and screw slots along the long arms (the horn's
        # screws self-tap into the slot's sides wherever its holes land)
        horn_shape(HORN_FACE_X - 2, HORN_FACE_X),
        cyl_x(8.5, HORN_FACE_X - 2, HORN_FACE_X + 4),
        *[slot_x(1.3, HORN_FACE_X - 2, HORN_FACE_X + 3, s * 12.0, 3.5) for s in (-1, 1)],
        cyl_x(BEARING_PRESS, -37, -30),                      # rear bearing
        *[cyl_z(M2_CLEAR, DECK_Z - 1, DECK_Z + 4, x, y) for x, y in PENDULUM_SCREWS],
    ]
    return body - union(holes)


def pendulum():
    """Both halves together, as assembled (for the checks and pictures)."""
    return pendulum_top() + pendulum_bottom()


HUB_PAD_D = 34.0          # glue pad against the shell
HUB_SCREW_R = 12.0        # 3 M2 screws from outside the shell into the pad


def hub(door):
    """Glued AND screwed inside the shell at a pole: a pad shaped like the shell
    + a boss. The poles never touch the floor (the ball rolls around the axle),
    so 3 small screw heads outside there don't matter, and they keep the hub
    from tearing loose when glue alone would let go (the motor hub carries the
    full drive torque). Drill the shell 2.2 mm at the marks; screws M2x6."""
    s = 1 if door else -1
    shell = Manifold.sphere(SHELL_INNER_R, 256)
    pad = cyl_y(HUB_PAD_D, min(s * 84, s * 92), max(s * 84, s * 92)) ^ shell
    screws = union([
        cyl_y(M2_TAP, min(s * 80, s * 92), max(s * 80, s * 92),
              HUB_SCREW_R * np.cos(a), HUB_SCREW_R * np.sin(a))
        for a in np.radians([90, 210, 330])])
    if door:
        boss = cyl_y(14, DOOR_HUB_Y, 84)
        holes = cyl_y(BEARING_PRESS, DOOR_HUB_Y - 1, DOOR_HUB_Y + 4) + cyl_y(4.5, DOOR_HUB_Y + 4, 86)
    else:
        boss = cyl_y(12, -84, MOTOR_HUB_Y)
        holes = d_shaft_y(MOTOR_HUB_Y - SHAFT_LEN + 1, MOTOR_HUB_Y + 1)
        # Set screw (M2) from below onto the shaft's flat, so the hub can't slip.
        y = (MOTOR_HUB_Y - SHAFT_LEN / 2 + 1)
        holes = holes + cyl_z(M2_TAP, -7, 0, 0, y)
    return (pad + boss) - holes - screws


# ---------- covers over the boards on the yoke's back ----------
COVER_WALL = 2.4   # 1.6 mm hooks snapped: thicker walls, no hooks
FEATHER_COVER_SCREWS = [(20.0, 3.45), (52.0, 3.45)]   # (y, z) on the spine


def board_cover(y0, y1, z_in, z_top, depth, screws=(), tie_slots=()):
    """A tunnel over a board on the back of the spine. Open at both ends (wires,
    USB). Held by M2 screws through tabs at `screws` and/or by the board's zip
    ties, which go over the lid (the walls are notched where a tie comes out
    of its slot). (A thin hook over the spine's edge snapped in a test print.)"""
    sx0, sx1 = SPINE_X
    w = COVER_WALL
    x_in = sx0 - depth
    body = (box(x_in - w, sx0, y0, y1, z_in - w, z_top + w)
            - box(x_in, sx0 + 1, y0 - 1, y1 + 1, z_in, z_top))
    for y, z in screws:
        body = body + box(sx0 - 2, sx0, y - 3.5, y + 3.5, z - 3.5, z + 3.5)
    for y, z in screws:
        body = body - cyl_x(M2_CLEAR, sx0 - 3, sx0 + 1, y, z)
    for c0, c1 in tie_slots:
        body = body - box(x_in, sx0 + 1, c0, c1, z_in - w - 1, z_in)
        body = body - box(x_in, sx0 + 1, c0, c1, z_top, z_top + w + 1)
    return body


def feather_cover():
    """Over the Feather and the jumper plugs on its pins (19 mm tall). The
    USB-C end (toward the door) is open; 2 screws M2x6 + its zip ties."""
    return board_cover(12, 64, 20 - FEATHER[1] / 2 - 0.5, 33, 19.5,
                       screws=FEATHER_COVER_SCREWS, tie_slots=[(29, 34)])


def driver_cover():
    """Over the motor driver. Held by the driver's zip ties over the lid."""
    return board_cover(-39, -12, -6.5, 20, 9.5, tie_slots=[(-28, -23)])


# ---------- the bought parts (for the preview and the clash check) ----------
def yoke_parts():
    sx0, sx1 = SPINE_X
    return {
        "servo": box(SERVO_BASE_X, TAB_X + 10.8, -SERVO_W / 2, SERVO_W / 2, SERVO_Z0, SERVO_Z1)
                 + box(TAB_X, TAB_X + 2.5, -2.5, 2.5, (SERVO_Z0 + SERVO_Z1) / 2 - 16.1,
                       (SERVO_Z0 + SERVO_Z1) / 2 + 16.1)
                 + cyl_x(5, TAB_X + 10.8, HORN_FACE_X - 2),
        "motor": box(-MOTOR_W / 2, MOTOR_W / 2, GEARBOX_Y, GEARBOX_Y + MOTOR_LEN, -MOTOR_H / 2, MOTOR_H / 2),
        # Feather taped flat on the spine's back, pins up, jumper plugs on them
        "feather + plugs": box(sx0 - 19, sx0, 13, 13 + FEATHER[0], 20 - FEATHER[1] / 2, 20 + FEATHER[1] / 2),
        "motor driver": box(sx0 - 9, sx0, -38, -38 + DRIVER[0], -6, -6 + DRIVER[1]),
        "door pin": cyl_y(3, 62, 82),
        "steer pin": cyl_x(3, -39, -19),
    }


def pendulum_parts():
    return {
        "battery": box(-BATTERY[0] / 2, BATTERY[0] / 2, -BATTERY[1] / 2, BATTERY[1] / 2, BASE_Z, BASE_Z + BATTERY[2]),
        "quarters": union([cyl_z(24.26, BASE_Z + 0.5 - COINS_PER_WELL * 1.75, BASE_Z + 0.5, x, y)
                           for x in (-17, 14) for y in (-13.2, 13.2)]),
        "BNO085": box(-2 - BNO[0] / 2, -2 + BNO[0] / 2, -BNO[1] / 2, BNO[1] / 2, DECK_Z + 2.5, DECK_Z + 5.5),
        "laser": box(LASER_X + 2.5, LASER_X + 5.5, LASER_Y - LASER[0] / 2, LASER_Y + LASER[0] / 2,
                     LASER_Z - LASER[1] / 2, LASER_Z + LASER[1] / 2),
        "horn": horn_shape(HORN_FACE_X - 2, HORN_FACE_X),
        "rear bearing": cyl_x(8, -36, -32) - cyl_x(3.05, -37, -31),
    }


def door_bearing():
    return cyl_y(8, DOOR_HUB_Y, DOOR_HUB_Y + 4) - cyl_y(3.05, DOOR_HUB_Y - 1, DOOR_HUB_Y + 5)


def motor_shaft():
    """Turns with the shell (it's in the hub), so it's not checked against 83 mm."""
    return cyl_y(SHAFT_D, GEARBOX_Y - SHAFT_LEN, GEARBOX_Y)


# ---------- checks ----------
def farthest(m):
    v = np.asarray(m.to_mesh().vert_properties)[:, :3]
    return float(np.linalg.norm(v, axis=1).max())


def check(parts):
    ok = True
    print("Fits inside the ball (moving parts within %.0f mm of the center):" % CLEAR_R)
    for name in ("yoke", "pendulum"):
        r = farthest(parts[name])
        ok &= r <= CLEAR_R
        print(f"  {name:10} reaches {r:5.1f} mm {'ok' if r <= CLEAR_R else 'TOO FAR'}")
    for name, m in {**yoke_parts(), **pendulum_parts()}.items():
        r = farthest(m)
        ok &= r <= CLEAR_R
        if r > CLEAR_R:
            print(f"  {name:10} reaches {r:5.1f} mm TOO FAR")
    still = union([parts["yoke"]] + list(yoke_parts().values())
                  + [parts[n] for n in ("feather_cover", "driver_cover") if n in parts])
    for name in ("feather_cover", "driver_cover"):
        if name in parts:
            r = farthest(parts[name])
            ok &= r <= CLEAR_R
            print(f"  {name:13} reaches {r:5.1f} mm {'ok' if r <= CLEAR_R else 'TOO FAR'}")
            touch = (parts[name] ^ union([parts["yoke"]] + list(yoke_parts().values()))).volume()
            ok &= touch < 1.0
            print(f"  {name:13} overlaps the yoke/boards by {touch:.1f} mm^3 "
                  f"{'(fits)' if touch < 1.0 else 'CLASH'}")
    swinging = union([parts["pendulum"]] + list(pendulum_parts().values()))
    worst = 0.0
    for angle in range(-35, 36, 5):
        clash = (swinging.rotate((angle, 0, 0)) ^ still).volume()
        worst = max(worst, clash)
    ok &= worst < 1.0
    print(f"Steering swing +/-35 degrees: largest overlap with the yoke {worst:.1f} mm^3 "
          f"{'(no collision)' if worst < 1.0 else 'COLLISION'}")
    return ok


# ---------- output ----------
def save_stl(m, path, lay_flat=None):
    if lay_flat:
        m = m.rotate(lay_flat)
    lo = np.asarray(m.to_mesh().vert_properties)[:, :3].min(axis=0)
    m = m.translate((-lo[0], -lo[1], -lo[2]))  # on the print bed
    mesh = m.to_mesh()
    v = np.asarray(mesh.vert_properties)[:, :3][np.asarray(mesh.tri_verts)]
    rec = np.zeros(len(v), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    n = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])
    rec["n"] = n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-12)
    rec["v"] = v
    with open(path, "wb") as f:
        f.write(path.stem.encode().ljust(80, b" "))
        f.write(np.uint32(len(v)).tobytes())
        f.write(rec.tobytes())


def preview(parts, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection
    colors = {"yoke": "#4a7fd6", "pendulum": "#e8a33d", "motor_hub": "#8a8a8a", "door_hub": "#8a8a8a",
              "feather_cover": "#7fa8e8", "driver_cover": "#7fa8e8"}
    bought = {**yoke_parts(), **pendulum_parts(), "door bearing": door_bearing(),
              "motor shaft": motor_shaft()}
    views = [("Side view (looking from the door, +y)", (0, 2), "x forward", "z up"),
             ("Front view (looking back, -x)", (1, 2), "y toward door", "z up"),
             ("Top view", (0, 1), "x forward", "y toward door")]
    fig, axes = plt.subplots(1, 3, figsize=(18, 6.5))
    for ax, (title, (i, j), xl, yl) in zip(axes, views):
        ax.add_patch(plt.Circle((0, 0), SHELL_INNER_R, fill=False, color="#7fb7e6", lw=2))
        ax.add_patch(plt.Circle((0, 0), CLEAR_R, fill=False, color="#7fb7e6", lw=0.8, ls="--"))
        for name, m in list(bought.items()):
            tri = _tris(m)
            ax.add_collection(PolyCollection(tri[:, :, [i, j]], facecolor="#555555",
                                             edgecolor="none", alpha=0.35))
        for name, m in parts.items():
            tri = _tris(m)
            ax.add_collection(PolyCollection(tri[:, :, [i, j]], facecolor=colors[name],
                                             edgecolor="none", alpha=0.55))
        ax.set_xlim(-95, 95)
        ax.set_ylim(-95, 95)
        ax.set_aspect("equal")
        ax.set_title(title)
        ax.set_xlabel(xl + " (mm)")
        ax.set_ylabel(yl + " (mm)")
        ax.grid(alpha=0.2)
    fig.suptitle("Ball frame draft: blue = yoke (on the axle), orange = pendulum (steers), "
                 "gray = hubs and bought parts; light blue circle = shell, dashed = 5 mm clearance")
    fig.tight_layout()
    fig.savefig(path, dpi=90)


def _tris(m):
    mesh = m.to_mesh()
    return np.asarray(mesh.vert_properties)[:, :3][np.asarray(mesh.tri_verts)]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    parts = {"yoke": yoke(), "pendulum": pendulum(), "motor_hub": hub(False), "door_hub": hub(True),
             "feather_cover": feather_cover(), "driver_cover": driver_cover()}
    ok = check(parts)
    # Print orientations: yoke and pendulum as assembled (z up); hubs boss-down.
    save_stl(parts["yoke"], OUT / "yoke.stl")
    save_stl(pendulum_top(), OUT / "pendulum_top.stl")        # deck on the bed, arms up
    save_stl(pendulum_bottom(), OUT / "pendulum_bottom.stl")  # base on the bed
    save_stl(parts["motor_hub"], OUT / "motor_hub.stl", lay_flat=(90, 0, 0))
    save_stl(parts["door_hub"], OUT / "door_hub.stl", lay_flat=(-90, 0, 0))
    save_stl(parts["feather_cover"], OUT / "feather_cover.stl", lay_flat=(0, -90, 0))  # lid down
    save_stl(parts["driver_cover"], OUT / "driver_cover.stl", lay_flat=(0, -90, 0))
    preview(parts, OUT / "frame_preview.png")
    print("Plastic (solid volume, before infill):")
    for name, m in parts.items():
        print(f"  {name:10} {m.volume() / 1000:5.1f} cm^3")
    print(f"Saved the STLs and frame_preview.png in {OUT}" + ("" if ok else "  -- FIX THE PROBLEMS ABOVE"))


if __name__ == "__main__":
    main()
