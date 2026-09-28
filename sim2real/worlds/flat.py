"""Curriculum stage 1: an empty, flat floor."""

from dataclasses import dataclass

import mujoco

from bodies.base import Body


@dataclass
class FlatWorld:
    # Floor surface. The floor has contact priority, so its friction is what counts.
    slide_friction: float = 0.9
    spin_friction: float = 0.005     # resists spinning in place
    roll_friction: float = 0.001     # m, rolling resistance
    timestep: float = 0.002          # s (500 Hz physics)

    def build(self, body: Body) -> mujoco.MjModel:
        parts = body.xml()
        friction = f"{self.slide_friction} {self.spin_friction} {self.roll_friction}"
        xml = f"""
<mujoco model="flat_world">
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
    {parts["worldbody"]}
  </worldbody>

  <actuator>{parts["actuator"]}
  </actuator>

  <sensor>{parts["sensor"]}
  </sensor>
</mujoco>
"""
        return mujoco.MjModel.from_xml_string(xml)
