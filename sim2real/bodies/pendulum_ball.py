"""Pendulum-driven spherical robot ("the ball").

Real-world build this models:
  - clear plastic shell (split sphere) with an axle fixed across it
  - a drive gear motor on the axle that swings a heavy pendulum forward/back
  - a micro servo that tilts the pendulum left/right (steering)
  - battery + ESP32 + IMU riding on the pendulum (that's the heavy part)

Every physical number lives in BallParams so that later phases can randomize
them (domain randomization) without touching the model-building code.
"""

from dataclasses import dataclass

import mujoco


@dataclass
class BallParams:
    # --- shell ---
    shell_radius: float = 0.09       # m (18 cm diameter ball)
    shell_mass: float = 0.15         # kg

    # --- pendulum: yoke (motor + frame near the axle) and bob (battery + electronics) ---
    yoke_mass: float = 0.08          # kg
    bob_mass: float = 0.22           # kg
    pendulum_length: float = 0.05    # m, axle -> bob center of mass
    bob_size: tuple = (0.06, 0.04, 0.03)  # m, full box dimensions (x, y, z)

    # --- drive motor (DC gear motor, e.g. N20 with encoder) ---
    drive_stall_torque: float = 0.35  # N*m at full command, zero speed
    drive_no_load_speed: float = 15.0  # rad/s at full command, zero load
    drive_armature: float = 1e-4     # kg*m^2, gearbox-reflected rotor inertia
    drive_damping: float = 1e-3      # N*m*s/rad, bearing/gear friction

    # --- steer servo (hobby micro servo, e.g. MG90S) ---
    steer_max_angle: float = 0.5     # rad (~29 deg) at full command
    steer_kp: float = 1.0            # N*m/rad, servo stiffness
    steer_kv: float = 0.02           # N*m*s/rad, servo damping
    steer_max_torque: float = 0.2    # N*m

    # --- contact with the floor ---
    slide_friction: float = 0.9
    spin_friction: float = 0.005     # resists spinning in place
    roll_friction: float = 0.001     # m, rolling resistance

    timestep: float = 0.002          # s (500 Hz physics)


# Names the rest of the code uses to find things in the model.
ACTUATORS = ("drive_motor", "steer_servo")  # action order: [drive, steer]
SHELL_BODY = "shell"


def _box_inertia(mass, size):
    x, y, z = size
    return (mass / 12 * (y * y + z * z),
            mass / 12 * (x * x + z * z),
            mass / 12 * (x * x + y * y))


def build_xml(p: BallParams = BallParams()) -> str:
    R = p.shell_radius
    l = p.pendulum_length
    shell_I = 2 / 3 * p.shell_mass * R * R  # thin hollow sphere
    bob_I = _box_inertia(p.bob_mass, p.bob_size)
    bx, by, bz = (s / 2 for s in p.bob_size)
    marker_r = R - 0.006
    friction = f"{p.slide_friction} {p.spin_friction} {p.roll_friction}"

    # Colored dots on the shell so you can see it rotate.
    markers = "\n".join(
        f'<geom type="sphere" size="0.007" pos="{x} {y} {z}" rgba="{c}" '
        f'contype="0" conaffinity="0"/>'
        for (x, y, z), c in [
            ((marker_r, 0, 0), "1 .2 .2 1"), ((-marker_r, 0, 0), "1 .2 .2 1"),
            ((0, marker_r, 0), ".2 .8 .2 1"), ((0, -marker_r, 0), ".2 .8 .2 1"),
            ((0, 0, marker_r), ".2 .2 1 1"), ((0, 0, -marker_r), ".2 .2 1 1"),
        ]
    )

    return f"""
<mujoco model="pendulum_ball">
  <option timestep="{p.timestep}" integrator="implicitfast"/>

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
          condim="6" friction="{friction}"/>

    <body name="{SHELL_BODY}" pos="0 0 {R}">
      <freejoint name="shell_free"/>
      <inertial pos="0 0 0" mass="{p.shell_mass}" diaginertia="{shell_I} {shell_I} {shell_I}"/>
      <geom name="shell" type="sphere" size="{R}" rgba=".7 .85 1 .25"
            condim="6" friction="{friction}"/>
      {markers}

      <!-- Yoke: swings around the axle, driven by the drive motor. -->
      <body name="yoke">
        <joint name="drive" type="hinge" axis="0 -1 0"
               armature="{p.drive_armature}" damping="{p.drive_damping}"/>
        <inertial pos="0 0 -0.01" mass="{p.yoke_mass}" diaginertia="1e-5 1e-5 1e-5"/>
        <geom type="cylinder" fromto="0 {-R * 0.95} 0 0 {R * 0.95} 0" size="0.004"
              rgba=".3 .3 .3 1" contype="0" conaffinity="0"/>

        <!-- Pendulum: tilted sideways by the steer servo. -->
        <body name="pendulum">
          <joint name="steer" type="hinge" axis="-1 0 0" damping="0.001" armature="5e-5"/>
          <inertial pos="0 0 {-l}" mass="{p.bob_mass}" diaginertia="{bob_I[0]} {bob_I[1]} {bob_I[2]}"/>
          <geom type="capsule" fromto="0 0 0 0 0 {-l}" size="0.004"
                rgba=".3 .3 .3 1" contype="0" conaffinity="0"/>
          <geom name="bob" type="box" pos="0 0 {-l}" size="{bx} {by} {bz}"
                rgba=".95 .6 .1 1" contype="0" conaffinity="0"/>
          <site name="imu" pos="0 0 {-l + bz}" size="0.005"/>
        </body>
      </body>
    </body>
  </worldbody>

  <actuator>
    <!-- DC motor: torque = stall * command - (stall / no_load_speed) * speed -->
    <general name="drive_motor" joint="drive" ctrllimited="true" ctrlrange="-1 1"
             gainprm="{p.drive_stall_torque}" biastype="affine"
             biasprm="0 0 {-p.drive_stall_torque / p.drive_no_load_speed}"
             forcelimited="true" forcerange="{-p.drive_stall_torque} {p.drive_stall_torque}"/>
    <!-- Position servo: target angle = max_angle * command -->
    <general name="steer_servo" joint="steer" ctrllimited="true" ctrlrange="-1 1"
             gainprm="{p.steer_kp * p.steer_max_angle}" biastype="affine"
             biasprm="0 {-p.steer_kp} {-p.steer_kv}"
             forcelimited="true" forcerange="{-p.steer_max_torque} {p.steer_max_torque}"/>
  </actuator>

  <sensor>
    <!-- Things the real robot can measure -->
    <framequat name="imu_orientation" objtype="site" objname="imu"/>
    <gyro name="imu_gyro" site="imu"/>
    <accelerometer name="imu_accel" site="imu"/>
    <jointpos name="drive_angle" joint="drive"/>
    <jointvel name="drive_speed" joint="drive"/>
    <jointpos name="steer_angle" joint="steer"/>
    <!-- Simulation-only ("privileged") ground truth -->
    <framepos name="true_position" objtype="body" objname="{SHELL_BODY}"/>
    <framelinvel name="true_velocity" objtype="body" objname="{SHELL_BODY}"/>
  </sensor>
</mujoco>
"""


def build_model(p: BallParams = BallParams()) -> mujoco.MjModel:
    return mujoco.MjModel.from_xml_string(build_xml(p))
