"""A sprawled walking robot with 4, 6 or 8 legs, 3 servos per leg (MuJoCo).

Each leg: hip servo (swings the leg forward/back, around a vertical axis), lift
servo and knee servo (both around a horizontal axis). Same leg as the Spider
Walker page: 28 mm hip bracket, 55 mm upper leg, 75 mm lower leg, hips 60 mm up.

Servos are MG90S-like position servos: they push toward the commanded angle
with at most 0.2 N*m (stall torque at ~5 V) and top out near 10 rad/s
(0.1 s per 60 degrees), and each reacts only once per 20 ms command.

Coordinates: x forward, y to the robot's left, z up (meters, like the ball).
"""

import math
from dataclasses import dataclass, field

import mujoco
import numpy as np

COXA, FEMUR, TIBIA = 0.028, 0.055, 0.075
HIP_HEIGHT = 0.060
SERVO_MASS = 0.0134                 # MG90S


@dataclass
class SpiderParams:
    legs: int = 4
    servo_torque: float = 0.2       # N*m, stall
    servo_speed: float = 10.0       # rad/s, no load
    servo_kp: float = 2.3           # N*m/rad: full torque at ~5 degrees of error
    foot_friction: float = 1.0      # TPU feet on carpet / wood
    reach: float = 0.090            # neutral foot distance from its hip (horizontal)
    extra_mass: float = 0.0         # kg added to the body (battery upgrades etc.)


def layout(n):
    """Leg names, mount points (body frame, m) and outward angles (rad)."""
    if n == 4:
        legs = [("FL", (0.045, 0.032), 45), ("FR", (0.045, -0.032), -45),
                ("BL", (-0.045, 0.032), 135), ("BR", (-0.045, -0.032), -135)]
        half = (0.055, 0.040)
    elif n == 6:
        legs = [(f"{s}{i + 1}", (x, sy * 0.038), sy * a)
                for s, sy in (("L", 1), ("R", -1))
                for i, (x, a) in enumerate([(0.050, 45), (0.0, 90), (-0.050, 135)])]
        half = (0.062, 0.042)
    elif n == 8:
        legs = [(f"{s}{i + 1}", (x, sy * 0.038), sy * a)
                for s, sy in (("L", 1), ("R", -1))
                for i, (x, a) in enumerate([(0.060, 35), (0.020, 75), (-0.020, 105), (-0.060, 145)])]
        half = (0.072, 0.042)
    else:
        raise ValueError("4, 6 or 8 legs")
    return [(name, mount, math.radians(a)) for name, mount, a in legs], half


def body_mass(n):
    """Frame + Feather + BNO085 + servo board + 2S battery + regulator, plus the
    hip servos (mounted on the body). Bigger frames for more legs."""
    return 0.150 + {4: 0.0, 6: 0.020, 8: 0.040}[n] + n * SERVO_MASS


def xml(p: SpiderParams) -> str:
    legs, half = layout(p.legs)
    damping = p.servo_torque / p.servo_speed
    act, leg_xml = [], []
    for name, (mx, my), a in legs:
        leg_xml.append(f"""
      <body name="hip_{name}" pos="{mx} {my} 0" euler="0 0 {math.degrees(a)}">
        <joint name="{name}_hip" axis="0 0 1" range="-60 60"/>
        <geom type="box" size="{COXA / 2} 0.006 0.004" pos="{COXA / 2} 0 0" mass="{SERVO_MASS + 0.003}" rgba=".24 .26 .25 1"/>
        <body name="femur_{name}" pos="{COXA} 0 0">
          <joint name="{name}_lift" axis="0 -1 0" range="-80 90"/>
          <geom type="capsule" fromto="0 0 0 {FEMUR} 0 0" size="0.005" mass="{SERVO_MASS + 0.006}" rgba=".24 .26 .25 1"/>
          <body name="tibia_{name}" pos="{FEMUR} 0 0">
            <joint name="{name}_knee" axis="0 -1 0" range="-150 20"/>
            <geom type="capsule" fromto="0 0 0 {TIBIA - 0.008} 0 0" size="0.004" mass="0.006" rgba=".24 .26 .25 1"/>
            <geom name="foot_{name}" type="sphere" pos="{TIBIA} 0 0" size="0.006" mass="0.002"
                  friction="{p.foot_friction} 0.01 0.001" rgba=".1 .1 .1 1"/>
          </body>
        </body>
      </body>""")
        for j in ("hip", "lift", "knee"):
            act.append(f'<position name="{name}_{j}" joint="{name}_{j}" kp="{p.servo_kp}" '
                       f'forcelimited="true" forcerange="{-p.servo_torque} {p.servo_torque}"/>')
    return f"""
<mujoco model="spider{p.legs}">
  <option timestep="0.002" integrator="implicitfast"/>
  <default>
    <joint damping="{damping}" armature="0.0002" limited="true"/>
    <geom contype="2" conaffinity="1" condim="3"/>
  </default>
  <worldbody>
    <geom name="floor" type="plane" size="20 20 0.1" contype="1" conaffinity="1" friction="1 0.01 0.001" rgba=".8 .8 .8 1"/>
    <body name="body" pos="0 0 {HIP_HEIGHT + 0.01}">
      <freejoint/>
      <geom type="box" size="{half[0]} {half[1]} 0.011" mass="{body_mass(p.legs) + p.extra_mass}" rgba=".9 .88 .84 1"/>
      <site name="imu"/>{"".join(leg_xml)}
    </body>
  </worldbody>
  <actuator>{"".join(act)}</actuator>
  <sensor>
    <framequat name="quat" objtype="site" objname="imu"/>
    <framepos name="pos" objtype="site" objname="imu"/>
  </sensor>
</mujoco>"""


def leg_ik(dx, dy, dz):
    """Foot target relative to the hip mount, in the leg's own frame (x outward,
    y sideways, z up) -> (hip, lift, knee) in rad. Knee bends down."""
    hip = math.atan2(dy, dx)
    r = math.hypot(dx, dy) - COXA
    d = min(math.hypot(r, dz), FEMUR + TIBIA - 1e-4)
    lift = math.atan2(dz, r) + math.acos(max(-1.0, min(1.0, (FEMUR ** 2 + d * d - TIBIA ** 2) / (2 * FEMUR * d))))
    kx, kz = FEMUR * math.cos(lift), FEMUR * math.sin(lift)
    knee = math.atan2(dz - kz, r - kx) - lift
    return hip, lift, knee


@dataclass
class Gait:
    """When each leg is in the air: offset (fraction of a cycle) and swing length."""
    name: str
    offsets: dict
    swing: float
    stride: float = 0.050
    lift: float = 0.025
    shift: float = 0.0              # weight-shift time before each lift (creep only)
    shift_scale: float = 0.5        # how far toward the middle of the other feet

    def cycle_time(self, speed):
        return self.stride / ((1 - self.swing) * speed)


def default_gait(n):
    if n == 4:   # creep: one leg at a time, lean away from it first
        return Gait("creep (one leg at a time)", {"BR": 0.0, "FR": 0.25, "BL": 0.5, "FL": 0.75},
                    swing=0.2, shift=0.05)
    if n == 6:   # tripod: front+back of one side with the middle of the other
        a, b = ["L1", "R2", "L3"], ["R1", "L2", "R3"]
    else:        # alternating tetrapod, like real spiders
        a, b = ["L1", "R2", "L3", "R4"], ["R1", "L2", "R3", "L4"]
    return Gait("tripod (3 legs at a time)" if n == 6 else "alternating 4 (like a real spider)",
                {**{k: 0.0 for k in a}, **{k: 0.5 for k in b}}, swing=0.45)


class Walker:
    """Open-loop scripted walking: foot paths -> leg IK -> servo commands."""

    def __init__(self, p: SpiderParams, gait: Gait | None = None):
        self.p = p
        self.legs, _ = layout(p.legs)
        self.gait = gait or default_gait(p.legs)
        self.neutral = {name: (m[0] + p.reach * math.cos(a), m[1] + p.reach * math.sin(a))
                        for name, m, a in self.legs}

    def foot(self, name, phase):
        """Foot target in the body frame (no weight shift): (x, y, z), in the air?"""
        g = self.gait
        nx, ny = self.neutral[name]
        s = (phase - g.offsets[name]) % 1.0
        if s < g.swing:
            u = s / g.swing
            sm = u * u * (3 - 2 * u)
            return (nx - g.stride / 2 + g.stride * sm, ny, g.lift * math.sin(math.pi * u)), True
        e = (s - g.swing) / (1 - g.swing)
        return (nx + g.stride / 2 - g.stride * e, ny, 0.0), False

    def _shift_target(self, name):
        g = self.gait
        pm = g.offsets[name] + g.swing / 2
        others = [self.foot(o, pm)[0] for o, _, _ in self.legs if o != name]
        return (g.shift_scale * sum(f[0] for f in others) / len(others),
                g.shift_scale * sum(f[1] for f in others) / len(others))

    def shift(self, phase):
        g = self.gait
        if g.shift <= 0:
            return 0.0, 0.0
        order = sorted(g.offsets, key=g.offsets.get)
        for i, name in enumerate(order):
            prev = order[i - 1]
            s = (phase - (g.offsets[name] - g.shift)) % 1.0
            if s < g.shift:
                a, b = self._shift_target(prev), self._shift_target(name)
                u = s / g.shift
                u = u * u * (3 - 2 * u)
                return a[0] + (b[0] - a[0]) * u, a[1] + (b[1] - a[1]) * u
            if s < g.shift + g.swing:
                return self._shift_target(name)
        return 0.0, 0.0

    def command(self, phase):
        """Servo angles (rad) for every actuator, in model order."""
        sx, sy = self.shift(phase)
        out = []
        for name, (mx, my), a in self.legs:
            (fx, fy, fz), _ = self.foot(name, phase)
            dx, dy = fx - sx - mx, fy - sy - my
            ca, sa = math.cos(-a), math.sin(-a)
            lx, ly = dx * ca - dy * sa, dx * sa + dy * ca
            out += leg_ik(lx, ly, fz - HIP_HEIGHT)
        return np.array(out)

    def in_air(self, phase):
        return [self.foot(name, phase)[1] for name, _, _ in self.legs]


def quat_to_rpy(q):
    w, x, y, z = q
    roll = math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x))))
    yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return roll, pitch, yaw


def walk(p: SpiderParams, speed=0.06, seconds=10.0, settle=1.0, gait=None, replay_fps=30, record=True):
    """Stand, then walk straight with the scripted gait. Returns (stats, replay)."""
    model = mujoco.MjModel.from_xml_string(xml(p))
    data = mujoco.MjData(model)
    w = Walker(p, gait)
    T = w.gait.cycle_time(speed)
    stand = w.command(0.0)
    # start standing (joints at the standing angles), just above the floor
    for i in range(model.nu):
        data.qpos[model.jnt_qposadr[model.actuator_trnid[i, 0]]] = stand[i]
    data.ctrl[:] = stand
    mujoco.mj_forward(model, data)
    ctrl_every = round(0.02 / model.opt.timestep)
    shot_every = round(1 / replay_fps / model.opt.timestep)
    steps = round((settle + seconds) / model.opt.timestep)
    rec = {"t": [], "pos": [], "quat": [], "q": []}
    hist = {"z": [], "roll": [], "pitch": [], "x": [], "y": [], "yaw": [], "sat": [], "amps": [], "torque": []}
    jq = [model.jnt_qposadr[model.actuator_trnid[i, 0]] for i in range(model.nu)]
    fell = False
    for k in range(steps):
        t = k * model.opt.timestep
        if k % ctrl_every == 0:
            phase = 0.0 if t < settle else ((t - settle) / T) % 1.0
            data.ctrl[:] = w.command(phase)
        mujoco.mj_step(model, data)
        if t >= settle and k % ctrl_every == 0:
            r, pi, ya = quat_to_rpy(data.sensor("quat").data)
            pos = data.sensor("pos").data
            hist["z"].append(pos[2]); hist["x"].append(pos[0]); hist["y"].append(pos[1])
            hist["roll"].append(r); hist["pitch"].append(pi); hist["yaw"].append(ya)
            frac = np.abs(data.actuator_force) / p.servo_torque
            hist["sat"].append(float(np.mean(frac > 0.98)))
            hist["torque"].append(float(frac.max()))
            # rough MG90S current: ~0.08 A each holding, up to ~0.7 A at stall
            hist["amps"].append(float(np.sum(0.08 + 0.62 * frac)))
            if pos[2] < 0.025 or abs(r) > 0.6 or abs(pi) > 0.6:
                fell = True
        if record and k % shot_every == 0:
            rec["t"].append(round(t, 3))
            rec["pos"].append([round(v * 1000, 1) for v in data.qpos[:3]])
            rec["quat"].append([round(v, 4) for v in data.qpos[3:7]])
            rec["q"].append([round(float(data.qpos[a]), 3) for a in jq])
    z = np.array(hist["z"])
    stats = {
        "legs": p.legs, "servos": model.nu, "gait": w.gait.name,
        "mass_kg": round(float(np.sum(model.body_mass)), 3),
        "cycle_s": round(T, 2),
        "speed_mm_s": round((hist["x"][-1] - hist["x"][0]) / seconds * 1000, 1),
        "bob_mm": round(float(np.std(z)) * 1000, 2),
        "height_mm": round(float(np.mean(z)) * 1000, 1),
        "roll_deg": round(float(np.degrees(np.sqrt(np.mean(np.square(hist["roll"]))))), 2),
        "pitch_deg": round(float(np.degrees(np.sqrt(np.mean(np.square(hist["pitch"]))))), 2),
        "sideways_mm": round(abs(hist["y"][-1] - hist["y"][0]) * 1000, 1),
        "turned_deg": round(abs(math.degrees(hist["yaw"][-1] - hist["yaw"][0])), 1),
        "servo_maxed_pct": round(float(np.mean(hist["sat"])) * 100, 1),
        "peak_torque_pct": round(float(np.percentile(hist["torque"], 99)) * 100, 0),
        "amps_avg": round(float(np.mean(hist["amps"])), 2),
        "amps_peak": round(float(np.percentile(hist["amps"], 99)), 2),
        "fell": fell,
    }
    replay = {"legs": p.legs, "layout": [[n, [m[0] * 1000, m[1] * 1000], a] for n, m, a in layout(p.legs)[0]],
              "half": [v * 1000 for v in layout(p.legs)[1]], "gait": w.gait.name,
              "offsets": w.gait.offsets, "swing": w.gait.swing, "cycle_s": T, "settle": settle, **rec}
    return stats, replay
