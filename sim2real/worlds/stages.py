"""The curriculum: four worlds, each adding something new to discover.

    stage 1  flat floor
    stage 2  + walls (a 4 x 4 m arena)
    stage 3  + objects to bump and push (light, medium, heavy, a rolling can)
    stage 4  + ramps (10, 18, 25 degrees) and surfaces (ice, carpet)

Each stage contains everything from the stages before it.

furniture=True (stages 2+) adds fixed furniture that blocks straight paths, like
a dorm room: a bed, a desk, a dresser and a divider. It's for testing maps, not
for training.
"""

import math
from dataclasses import dataclass

import mujoco
import numpy as np

from bodies.base import Body

STAGE_NAMES = {1: "flat floor", 2: "walls", 3: "objects", 4: "ramps & surfaces"}
HALF = 2.0  # arena half-width (m)

# name: (shape, size, mass kg, color)
OBJECTS = {
    "light_box": ("box", "0.04 0.04 0.04", 0.1, ".3 .8 .3 1"),
    "medium_box": ("box", "0.06 0.06 0.06", 0.5, ".3 .5 .9 1"),
    "heavy_box": ("box", "0.1 0.1 0.1", 5.0, ".8 .3 .3 1"),
    "can": ("cylinder", "0.04 0.06", 0.2, ".9 .8 .2 1"),
}
# name: (center x, y, half-size x, y) of fixed furniture (all 30 cm tall)
FURNITURE = {
    "bed": (1.45, 0.6, 0.55, 0.45),
    "desk": (-1.5, 1.2, 0.5, 0.3),
    "dresser": (0.6, -1.5, 0.3, 0.25),
    "divider": (-0.5, -0.7, 0.7, 0.03),
}
# (start x, start y, direction it rises toward in degrees, slope in degrees)
RAMPS = [(0.8, 0.9, 0, 10), (-0.9, 0.5, 90, 18), (0.3, -1.0, 180, 25)]
RAMP_LENGTH, RAMP_HALF_WIDTH, RAMP_HALF_THICKNESS = 0.6, 0.3, 0.15
# name: (center x, y, half-size, slide / spin / roll friction, color)
PATCHES = {
    "ice": (-1.2, -1.2, 0.5, "0.15 0.001 0.0002", ".45 .75 1 1"),
    "carpet": (1.3, -0.2, 0.5, "1.2 0.01 0.004", ".55 .35 .65 1"),
}


def _quat_mul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return (w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2)


def _ramp_geom(i, x0, y0, heading_deg, slope_deg):
    """A tilted box, half sunk into the floor, so its top face is a slope that
    starts at floor level and rises along `heading`."""
    yaw, a = math.radians(heading_deg), math.radians(slope_deg)
    d = np.array([math.cos(yaw), math.sin(yaw)])
    top_center = np.array([*(np.array([x0, y0]) + RAMP_LENGTH / 2 * math.cos(a) * d),
                           RAMP_LENGTH / 2 * math.sin(a)])
    normal = np.array([*(-math.sin(a) * d), math.cos(a)])
    center = top_center - RAMP_HALF_THICKNESS * normal
    quat = _quat_mul((math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)),
                     (math.cos(-a / 2), 0, math.sin(-a / 2), 0))
    return (f'<geom name="ramp{i}" type="box" pos="{center[0]:.4f} {center[1]:.4f} '
            f'{center[2]:.4f}" quat="{" ".join(f"{q:.5f}" for q in quat)}" '
            f'size="{RAMP_LENGTH / 2} {RAMP_HALF_WIDTH} {RAMP_HALF_THICKNESS}" '
            f'rgba=".75 .7 .6 1"/>')


@dataclass
class StageWorld:
    stage: int = 1
    # Floor surface. The floor has contact priority, so its friction is what counts.
    slide_friction: float = 0.9
    spin_friction: float = 0.005     # resists spinning in place
    roll_friction: float = 0.001     # m, rolling resistance
    timestep: float = 0.002          # s (500 Hz physics)
    # Start the robot at a random spot instead of the center (stages 2+). Puts it
    # near walls and objects more often, which goals like "stop 30 cm from what's
    # in front" need.
    random_start: bool = False
    furniture: bool = False

    def build(self, body: Body) -> mujoco.MjModel:
        parts = body.xml()
        friction = f"{self.slide_friction} {self.spin_friction} {self.roll_friction}"
        extras = []
        if self.stage >= 2:
            t, h = 0.05, 0.125  # wall half-thickness, half-height
            for name, pos, size in [("north", f"0 {HALF + t} {h}", f"{HALF + 2 * t} {t} {h}"),
                                    ("south", f"0 {-HALF - t} {h}", f"{HALF + 2 * t} {t} {h}"),
                                    ("east", f"{HALF + t} 0 {h}", f"{t} {HALF} {h}"),
                                    ("west", f"{-HALF - t} 0 {h}", f"{t} {HALF} {h}")]:
                extras.append(f'<geom name="wall_{name}" type="box" pos="{pos}" '
                              f'size="{size}" rgba=".55 .55 .6 1"/>')
        if self.furniture and self.stage >= 2:
            for name, (x, y, hx, hy) in FURNITURE.items():
                extras.append(f'<geom name="{name}" type="box" pos="{x} {y} 0.15" '
                              f'size="{hx} {hy} 0.15" rgba=".6 .45 .3 1"/>')
        if self.stage >= 3:
            for name, (shape, size, mass, rgba) in OBJECTS.items():
                extras.append(f'<body name="{name}" pos="0 0 0.2"><freejoint/>'
                              f'<geom type="{shape}" size="{size}" mass="{mass}" '
                              f'rgba="{rgba}"/></body>')
        if self.stage >= 4:
            extras += [_ramp_geom(i, *ramp) for i, ramp in enumerate(RAMPS)]
            for name, (x, y, half, fric, rgba) in PATCHES.items():
                extras.append(f'<geom name="{name}" type="box" pos="{x} {y} 0.001" '
                              f'size="{half} {half} 0.001" priority="2" condim="6" '
                              f'friction="{fric}" rgba="{rgba}"/>')

        xml = f"""
<mujoco model="stage_{self.stage}">
  <option timestep="{self.timestep}" integrator="implicitfast"/>

  <visual>
    <global offwidth="1280" offheight="720"/>
    <headlight ambient=".4 .4 .4" diffuse=".6 .6 .6"/>
  </visual>

  <asset>
    <texture name="grid" type="2d" builtin="checker" rgb1=".85 .85 .85" rgb2=".65 .65 .7"
             width="512" height="512"/>
    <material name="grid" texture="grid" texrepeat="4 4" texuniform="true"/>
    <texture name="sky" type="skybox" builtin="gradient" rgb1=".6 .8 1" rgb2="1 1 1"
             width="512" height="512"/>
  </asset>

  <worldbody>
    <light pos="0 0 4" dir="0 0 -1" directional="true"/>
    <geom name="floor" type="plane" size="0 0 0.05" material="grid"
          condim="6" priority="1" friction="{friction}"/>
    {chr(10).join(extras)}
    {parts["worldbody"]}
  </worldbody>

  <actuator>{parts["actuator"]}
  </actuator>

  <sensor>{parts["sensor"]}
  </sensor>
</mujoco>
"""
        return mujoco.MjModel.from_xml_string(xml)

    @staticmethod
    def _robot_qpos(model) -> int:
        """Where the robot's free joint (its position) starts in qpos: the free
        joint that doesn't belong to one of the world's objects."""
        for j in range(model.njnt):
            if (model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE
                    and model.body(model.jnt_bodyid[j]).name not in OBJECTS):
                return model.jnt_qposadr[j]
        raise ValueError("no free-moving robot in the model")

    def sample_physics(self, rng: np.random.Generator) -> dict:
        """A random floor, from slippery to grippy, smooth to rug-like."""
        return {"floor_grip": rng.uniform(0.4, 1.2), "rolling_resistance": rng.uniform(0.5, 3.0)}

    def apply_physics(self, model, physics: dict) -> None:
        model.geom_friction[model.geom("floor").id] = [
            physics.get("floor_grip", self.slide_friction), self.spin_friction,
            self.roll_friction * physics.get("rolling_resistance", 1.0)]

    def on_reset(self, model, data, rng: np.random.Generator) -> None:
        """Scatter the objects to new random spots, away from the ball and ramps
        (and with random_start, put the robot somewhere random first)."""
        start = (0.0, 0.0)
        if self.random_start and self.stage >= 2:
            start = tuple(rng.uniform(-HALF + 0.4, HALF - 0.4, size=2))
            if self.stage >= 4:  # not on a ramp or under one
                while any(np.hypot(start[0] - x - 0.3 * math.cos(math.radians(h)),
                                   start[1] - y - 0.3 * math.sin(math.radians(h))) < 0.6
                          for x, y, h, _ in RAMPS):
                    start = tuple(rng.uniform(-HALF + 0.4, HALF - 0.4, size=2))
            data.qpos[self._robot_qpos(model):][:2] = start
        if self.stage < 3:
            return
        keep_clear = [start]
        if self.stage >= 4:
            keep_clear += [(x + 0.3 * math.cos(math.radians(h)), y + 0.3 * math.sin(math.radians(h)))
                           for x, y, h, _ in RAMPS]
        for name in OBJECTS:
            while True:
                pos = rng.uniform(-HALF + 0.3, HALF - 0.3, size=2)
                if all(np.hypot(*(pos - c)) > 0.5 for c in keep_clear):
                    break
            keep_clear.append(tuple(pos))
            adr = model.joint(model.body(name).jntadr[0]).qposadr[0]
            data.qpos[adr:adr + 7] = [*pos, 0.12, 1, 0, 0, 0]
