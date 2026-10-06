"""Pendulum-driven spherical robot ("the ball").

Real-world build this models:
  - clear plastic shell (split sphere) with an axle fixed across it
  - a drive gear motor on the axle that swings a heavy pendulum forward/back
  - a micro servo that tilts the pendulum left/right (steering)
  - battery + ESP32 + IMU riding on the pendulum (that's the heavy part)

Every physical number lives in BallParams so that later phases can randomize
them (domain randomization) without touching the model-building code.
"""

import math
from dataclasses import dataclass

import mujoco
import numpy as np

from bodies.base import Body, Channel


@dataclass
class BallParams:
    # --- shell ---
    shell_radius: float = 0.0889     # m (Kaytee 7" hamster ball: 17.78 cm measured)
    shell_mass: float = 0.22         # kg (weighed: 0.49 lb with its door)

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
    drive_deadband: float = 0.12     # commands below this don't turn the motor
    encoder_counts_per_rev: int = 2800  # 7 pulses x 4 edges x 100:1 gearbox

    # --- steer servo (hobby micro servo, e.g. MG90S) ---
    steer_max_angle: float = 0.5     # rad (~29 deg) at full command
    steer_kp: float = 1.0            # N*m/rad, servo stiffness
    steer_kv: float = 0.02           # N*m*s/rad, servo damping
    steer_max_torque: float = 0.2    # N*m

    # --- forward distance sensor (VL53L0X laser time-of-flight) ---
    range_min: float = 0.03          # m, closer than this reads as this
    range_max: float = 1.2           # m, nothing in range reads as this


# Names the rest of the code uses to find things in the model.
ACTUATORS = ("drive_motor", "steer_servo")  # action order: [drive, steer]
SHELL_BODY = "shell"
# Geom groups: the world is in group 0; the robot's internal parts are in group 2
# so the distance sensor's laser can ignore them (it only "sees" groups 0 and 1).
INTERNAL_GROUP = 2
LASER_SEES = np.array([1, 1, 0, 0, 0, 0], dtype=np.uint8)


def _box_inertia(mass, size):
    x, y, z = size
    return (mass / 12 * (y * y + z * z),
            mass / 12 * (x * x + z * z),
            mass / 12 * (x * x + y * y))


class PendulumBall(Body):
    actuators = ACTUATORS
    battery_powered = (True, False)  # the drive motor weakens as the battery drains

    def __init__(self, params: BallParams = BallParams(), control_dt: float = 0.02,
                 laser: bool = True):
        """laser=False: no distance sensor. The real VL53L0X can't see through the
        hamster-ball shell (it reads the shell itself; hardware/measurements.md)."""
        self.p = params
        self.laser = laser
        self.deadband = (params.drive_deadband, 0.0)
        # Speed = encoder counts in one control step, so it comes in steps this big.
        encoder_step = 2 * math.pi / params.encoder_counts_per_rev / control_dt
        self.channels = (
            # Noise levels: the real BNO085 measured on a desk (hardware/measurements.md)
            # was much calmer (gravity 0.0005, gyro 0.0008 rad/s, accel 0.02); these
            # keep ~5x margin for motor vibration inside a rolling ball.
            # Which way is down, as the IMU sees it (from its orientation estimate).
            # (The real BNO085 reports the opposite sign: the robot uses -gravity.)
            Channel("gravity_x", 1.0, noise=0.003, bias=0.02),
            Channel("gravity_y", 1.0, noise=0.003, bias=0.02),
            Channel("gravity_z", 1.0, noise=0.003, bias=0.02),
            # How fast the IMU is rotating (rad/s).
            Channel("gyro_x", 5.0, noise=0.005, bias=0.005),
            Channel("gyro_y", 5.0, noise=0.005, bias=0.005),
            Channel("gyro_z", 5.0, noise=0.005, bias=0.005),
            # Acceleration including gravity (m/s^2).
            Channel("accel_x", 10.0, noise=0.05, bias=0.1),
            Channel("accel_y", 10.0, noise=0.05, bias=0.1),
            Channel("accel_z", 10.0, noise=0.05, bias=0.1),
            # Drive motor speed from encoder counts (rad/s).
            Channel("drive_speed", params.drive_no_load_speed, resolution=encoder_step),
            # Distance to whatever is straight ahead of the pendulum (m). Measured:
            # jitter 0.3 cm at 28 cm, 0.8 at 56, 2.8 at 74 (grows ~ distance^2), and
            # a new reading only every ~38 ms, i.e. every other 20 ms step.
            Channel("distance", params.range_max, noise=0.003, noise_growth=0.05,
                    resolution=0.001, every=2, out_of_range=params.range_max),
        )
        if not laser:
            self.channels = self.channels[:-1]

    def xml(self) -> dict:
        p = self.p
        R = p.shell_radius
        l = p.pendulum_length
        shell_I = 2 / 3 * p.shell_mass * R * R  # thin hollow sphere
        bob_I = _box_inertia(p.bob_mass, p.bob_size)
        bx, by, bz = (s / 2 for s in p.bob_size)
        marker_r = R - 0.006

        # Colored dots on the shell so you can see it rotate.
        markers = "\n".join(
            f'<geom type="sphere" size="0.007" pos="{x} {y} {z}" rgba="{c}" '
            f'contype="0" conaffinity="0" group="{INTERNAL_GROUP}"/>'
            for (x, y, z), c in [
                ((marker_r, 0, 0), "1 .2 .2 1"), ((-marker_r, 0, 0), "1 .2 .2 1"),
                ((0, marker_r, 0), ".2 .8 .2 1"), ((0, -marker_r, 0), ".2 .8 .2 1"),
                ((0, 0, marker_r), ".2 .2 1 1"), ((0, 0, -marker_r), ".2 .2 1 1"),
            ]
        )

        worldbody = f"""
    <body name="{SHELL_BODY}" pos="0 0 {R}">
      <freejoint name="shell_free"/>
      <inertial pos="0 0 0" mass="{p.shell_mass}" diaginertia="{shell_I} {shell_I} {shell_I}"/>
      <geom name="shell" type="sphere" size="{R}" rgba=".7 .85 1 .25" condim="6"/>
      {markers}

      <!-- Yoke: swings around the axle, driven by the drive motor. -->
      <body name="yoke">
        <joint name="drive" type="hinge" axis="0 -1 0"
               armature="{p.drive_armature}" damping="{p.drive_damping}"/>
        <inertial pos="0 0 -0.01" mass="{p.yoke_mass}" diaginertia="1e-5 1e-5 1e-5"/>
        <geom type="cylinder" fromto="0 {-R * 0.95} 0 0 {R * 0.95} 0" size="0.004"
              rgba=".3 .3 .3 1" contype="0" conaffinity="0" group="{INTERNAL_GROUP}"/>

        <!-- Pendulum: tilted sideways by the steer servo. -->
        <body name="pendulum">
          <joint name="steer" type="hinge" axis="-1 0 0" damping="0.001" armature="5e-5"/>
          <inertial pos="0 0 {-l}" mass="{p.bob_mass}" diaginertia="{bob_I[0]} {bob_I[1]} {bob_I[2]}"/>
          <geom type="capsule" fromto="0 0 0 0 0 {-l}" size="0.004"
                rgba=".3 .3 .3 1" contype="0" conaffinity="0" group="{INTERNAL_GROUP}"/>
          <geom name="bob" type="box" pos="0 0 {-l}" size="{bx} {by} {bz}"
                rgba=".95 .6 .1 1" contype="0" conaffinity="0" group="{INTERNAL_GROUP}"/>
          <site name="imu" pos="0 0 {-l + bz}" size="0.005"/>
          <!-- Distance sensor at axle height (the ball's center), looking forward (+x).
               Mounted this high so a slightly tilted pendulum doesn't make it see
               the floor: at 9 cm, 6 degrees of tilt only reaches the floor ~85 cm
               ahead (at 4 cm, low on the bob, it was ~40 cm). -->
          <site name="rangefinder" pos="{bx + 0.001} 0 0" size="0.004" rgba="1 0 0 1"/>
        </body>
      </body>
    </body>"""

        actuator = f"""
    <!-- DC motor: torque = stall * command - (stall / no_load_speed) * speed -->
    <general name="drive_motor" joint="drive" ctrllimited="true" ctrlrange="-1 1"
             gainprm="{p.drive_stall_torque}" biastype="affine"
             biasprm="0 0 {-p.drive_stall_torque / p.drive_no_load_speed}"
             forcelimited="true" forcerange="{-p.drive_stall_torque} {p.drive_stall_torque}"/>
    <!-- Position servo: target angle = max_angle * command -->
    <general name="steer_servo" joint="steer" ctrllimited="true" ctrlrange="-1 1"
             gainprm="{p.steer_kp * p.steer_max_angle}" biastype="affine"
             biasprm="0 {-p.steer_kp} {-p.steer_kv}"
             forcelimited="true" forcerange="{-p.steer_max_torque} {p.steer_max_torque}"/>"""

        sensor = f"""
    <!-- Things the real robot can measure -->
    <framequat name="imu_orientation" objtype="site" objname="imu"/>
    <gyro name="imu_gyro" site="imu"/>
    <accelerometer name="imu_accel" site="imu"/>
    <jointvel name="drive_speed" joint="drive"/>
    <!-- Simulation-only ("privileged") ground truth -->
    <framepos name="true_position" objtype="body" objname="{SHELL_BODY}"/>
    <framelinvel name="true_velocity" objtype="body" objname="{SHELL_BODY}"/>"""

        return {"worldbody": worldbody, "actuator": actuator, "sensor": sensor}

    def read_sensors(self, model, data) -> np.ndarray:
        # Rotate the world's "down" into the IMU's own frame.
        imu_to_world = np.empty(9)
        mujoco.mju_quat2Mat(imu_to_world, data.sensor("imu_orientation").data)
        gravity = imu_to_world.reshape(3, 3).T @ np.array([0.0, 0.0, -1.0])
        return np.concatenate([
            gravity,
            data.sensor("imu_gyro").data,
            data.sensor("imu_accel").data,
            data.sensor("drive_speed").data,
            [self._laser_distance(model, data)] if self.laser else [],
        ])

    def _laser_distance(self, model, data) -> float:
        """Cast a ray forward from the sensor. It ignores the robot's own parts
        (clear shell and internals), like a sensor looking out through a window."""
        site = model.site("rangefinder").id
        forward = data.site_xmat[site].reshape(3, 3)[:, 0]
        hit = mujoco.mj_ray(model, data, data.site_xpos[site], forward, LASER_SEES, 1,
                            model.body(SHELL_BODY).id, np.zeros(1, np.int32))
        hit *= getattr(self, "laser_scale", 1.0)  # an uncalibrated laser reads long/short
        if hit < 0 or hit > self.p.range_max:
            return self.p.range_max
        return max(hit, self.p.range_min)

    def imu_yaw(self, model, data) -> float:
        """Which way the IMU faces (radians), like the BNO085's own fused heading
        (its "game rotation vector"). It isn't part of the brain's input; dead
        reckoning uses it. The real chip drifts slowly (no magnetometer), so this
        drifts too, at a random steady rate, plus a little noise."""
        forward = data.site_xmat[model.site("imu").id].reshape(3, 3)[:, 0]
        yaw = math.atan2(forward[1], forward[0])
        drift = getattr(self, "heading_drift", 0.0) * data.time
        return yaw + drift + np.random.normal(0.0, 0.002)

    def privileged(self, model, data) -> dict:
        axle = data.xmat[model.body(SHELL_BODY).id].reshape(3, 3)[:, 1]
        forward = np.cross(axle, [0, 0, 1])
        return {
            "position": data.sensor("true_position").data.copy(),
            "velocity": data.sensor("true_velocity").data.copy(),
            "heading": math.atan2(forward[1], forward[0]),
        }

    def sample_physics(self, rng) -> dict:
        """A random variation of this ball, for domain randomization."""
        u = rng.uniform
        return {
            "shell_mass": u(0.8, 1.2),        # multipliers of the design values...
            "pendulum_mass": u(0.8, 1.2),
            "pendulum_length": u(0.85, 1.15),
            "motor_strength": u(0.7, 1.3),
            "motor_speed": u(0.8, 1.2),
            "servo_stiffness": u(0.7, 1.3),
            "deadband": u(0.05, 0.2),          # ...except these, which are values
            "imu_tilt_deg": tuple(u(-6, 6, size=2)),   # real "flat" read ~5 deg off
            # The real laser read 20-30% long before calibration.
            "laser_scale": u(0.75, 1.3),
            # Fused heading drifts ~0.5 deg/min on the real chip; allow up to 1.
            "heading_drift": u(-3e-4, 3e-4),   # rad/s
        }

    def apply_physics(self, model, physics: dict) -> None:
        p, f = self.p, physics.get
        if not hasattr(self, "_design"):  # remember the design values once
            ids = [model.body(n).id for n in (SHELL_BODY, "yoke", "pendulum")]
            self._design = {"mass": model.body_mass[ids].copy(),
                            "inertia": model.body_inertia[ids].copy(),
                            "bob_com": model.body_ipos[ids[2]].copy()}
            self._ids = ids
        shell, yoke, bob = self._ids
        d = self._design

        # Masses (inertia scales with mass) and how far the weight hangs.
        for i, body, factor in [(0, shell, f("shell_mass", 1.0)),
                                (1, yoke, f("pendulum_mass", 1.0)),
                                (2, bob, f("pendulum_mass", 1.0))]:
            model.body_mass[body] = d["mass"][i] * factor
            model.body_inertia[body] = d["inertia"][i] * factor
        model.body_ipos[bob] = d["bob_com"] * f("pendulum_length", 1.0)

        # Drive motor: torque = stall * command - (stall / no_load_speed) * speed
        stall = p.drive_stall_torque * f("motor_strength", 1.0)
        no_load = p.drive_no_load_speed * f("motor_speed", 1.0)
        drive = model.actuator("drive_motor").id
        model.actuator_gainprm[drive, 0] = stall
        model.actuator_biasprm[drive, 2] = -stall / no_load
        model.actuator_forcerange[drive] = [-stall, stall]
        self.deadband = (f("deadband", p.drive_deadband), 0.0)

        # Steering servo stiffness and damping.
        k = f("servo_stiffness", 1.0)
        steer = model.actuator("steer_servo").id
        model.actuator_gainprm[steer, 0] = p.steer_kp * k * p.steer_max_angle
        model.actuator_biasprm[steer, 1:3] = [-p.steer_kp * k, -p.steer_kv * k]

        self.laser_scale = f("laser_scale", 1.0)
        self.heading_drift = f("heading_drift", 0.0)

        # IMU glued on slightly crooked.
        ax, ay = np.radians(f("imu_tilt_deg", (0.0, 0.0)))
        quat = np.empty(4)
        mujoco.mju_mulQuat(quat, [np.cos(ax / 2), np.sin(ax / 2), 0, 0],
                           [np.cos(ay / 2), 0, np.sin(ay / 2), 0])
        model.site_quat[model.site("imu").id] = quat

    def on_reset(self, model, data, rng) -> None:
        # Face a random direction so the brain can't learn "forward is always +x".
        yaw = rng.uniform(-math.pi, math.pi)
        adr = model.joint("shell_free").qposadr[0]
        data.qpos[adr + 3:adr + 7] = [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]
