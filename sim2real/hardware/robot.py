"""The real ball: read sensors, run the trained brain, drive the motor and servo.

Everything here mirrors the simulation exactly (envs/robot_env.py,
bodies/pendulum_ball.py, envs/memory.py, tasks/sensor_goals.py), because the
brain only works if it sees numbers shaped the way it learned them:

    one frame (12 numbers) = gravity (3, in g, pointing DOWN)
                           + gyro (3, rad/s, / 5)
                           + accel (3, m/s^2, / 10)
                           + drive speed (rad/s from the encoder, / 15)
                           + last drive command, last steer command
    brain input (56)       = the last 4 frames, oldest first
                           + goal [speed, turn, distance, tilt] / [8, 1.5, 1.2, 0.3]
                           + goal mask (which parts count)

Mounting: BNO085 on the pendulum, chip side up, its x arrow pointing forward
(the way the ball rolls for a positive drive command), y to the left.

Directions, checked in the simulation:
  drive +  -> rolls toward the BNO085's x arrow, and the encoder speed is +
  steer +  -> the BNO085's gravity_y (as the chip reports it) goes negative,
              and while rolling the ball turns RIGHT
If the real wiring does the opposite, flip the matching *_SIGN below (code.py
option 11 tells you which).

Hardware access is kept in FeatherHardware, so the same Robot class can be
tested in the simulation on a laptop (scripts/test_robot_code.py).
"""

import math

from mlp import MLP, bump_probability, drive_command

# ---- settings for your build (option 11 helps you check them) ----
ENCODER_PINS = ("D5", "D6")   # encoder A, B
SERVO_PIN = "D9"
MOTOR_CHANNEL = 0             # 0 = motor A terminals on the SparkFun driver, 1 = B
DRIVE_SIGN = 1                # -1 if a positive command rolls the ball backward
ENCODER_SIGN = 1              # -1 if rolling forward reads a negative speed
STEER_SIGN = 1                # -1 if steer + makes gravity_y go positive
SERVO_CENTER_DEG = 90         # servo angle with the pendulum hanging straight
STEER_MAX_DEG = 28.6          # full steer command (the simulation's 0.5 rad)
COUNTS_PER_REV = 2800         # 7 pulses x 4 edges x 100:1 gearbox

# ---- copied from the simulation (do not change) ----
G = 9.80665
DT = 0.02                     # one step = 20 ms
FRAMES = 4                    # short-term memory
BUMP_HISTORY = 8
BUMP_THRESHOLD, BUMP_STEPS = 0.5, 3
MAX_COMMAND_CHANGE = 0.25     # slew-rate limit per step
OBS_LIMIT = 10.0
GOAL_SCALE = (8.0, 1.5, 1.2, 0.3)


def clip(x, low, high):
    return low if x < low else high if x > high else x


class FeatherHardware:
    """The real parts: BNO085, SparkFun Qwiic motor driver, encoder, servo."""

    def __init__(self, i2c, imu, need_motor=True):
        import board
        import pwmio
        import rotaryio
        self.imu = imu
        self.encoder = rotaryio.IncrementalEncoder(
            getattr(board, ENCODER_PINS[0]), getattr(board, ENCODER_PINS[1]), divisor=1)
        self.servo = pwmio.PWMOut(getattr(board, SERVO_PIN), frequency=50)
        self.motor = None
        try:
            self.motor = MotorDriver(i2c)
        except Exception as error:
            if need_motor:
                raise
            print("  (no motor driver:", error, ")")
        self.set_servo(0.0)

    def read_imu(self):
        """gravity (pointing UP, as the BNO085 reports it, m/s^2), gyro, accel."""
        if hasattr(self.imu, "read"):  # the fast reader (bno_fast.py)
            return self.imu.read()
        return self.imu.gravity, self.imu.gyro, self.imu.acceleration

    def encoder_counts(self):
        return self.encoder.position * ENCODER_SIGN

    def set_motor(self, command):
        if self.motor:
            self.motor.drive(MOTOR_CHANNEL, command * DRIVE_SIGN)

    def set_servo(self, command):
        angle = SERVO_CENTER_DEG + STEER_SIGN * command * STEER_MAX_DEG
        pulse_us = 1500 + (angle - 90) / 90 * 1000  # 500-2500 us for a 180 deg servo
        self.servo.duty_cycle = int(pulse_us / 20000 * 65535)

    def stop(self):
        self.set_motor(0.0)
        if self.motor:
            self.motor.disable()
        self.set_servo(0.0)


class MotorDriver:
    """SparkFun Qwiic Motor Driver (SCMD), talked to directly over I2C."""
    ADDRESS, ID, ID_WORD = 0x5D, 0x01, 0xA9
    MA_DRIVE, ENABLE, STATUS = 0x20, 0x70, 0x77

    def __init__(self, i2c, address=ADDRESS):
        import time
        from adafruit_bus_device.i2c_device import I2CDevice
        self.device = I2CDevice(i2c, address)
        chip_id = self._read(self.ID)
        if chip_id != self.ID_WORD:
            raise RuntimeError("motor driver answered 0x%02X, expected 0xA9" % chip_id)
        start = time.monotonic()
        while not self._read(self.STATUS) & 0x01:  # wait until it's ready
            if time.monotonic() - start > 2:
                raise RuntimeError("motor driver never became ready")
            time.sleep(0.01)
        self.drive(0, 0.0)
        self.drive(1, 0.0)
        self._write(self.ENABLE, 0x01)

    def _read(self, register):
        buffer = bytearray(1)
        with self.device as d:
            d.write_then_readinto(bytes([register]), buffer)
        return buffer[0]

    def _write(self, register, value):
        with self.device as d:
            d.write(bytes([register, value]))

    def drive(self, channel, command):
        """command -1..1 -> register 1..255 (128 = stop)."""
        self._write(self.MA_DRIVE + channel, 128 + round(127 * clip(command, -1.0, 1.0)))

    def disable(self):
        self._write(self.ENABLE, 0x00)


class Robot:
    """One call to step() = one 20 ms step of the trained brain."""

    def __init__(self, hardware, brain_folder="brain"):
        self.hw = hardware
        self.actor = MLP(brain_folder, "actor")
        self.bump = MLP(brain_folder, "bump")
        self.reset()

    def reset(self):
        self.last_action = [0.0, 0.0]
        self.frames = []
        self.history = []
        self.bump_streak = 0
        self.last_counts = self.hw.encoder_counts()
        self.goal(speed=0.0, turn=0.0)

    def goal(self, speed=None, turn=None):
        """Speed in rad/s of the drive motor (+ forward, up to 8), turn in rad/s
        (+ left, up to 1.2). Leave one out and the brain ignores it."""
        self.target = [speed or 0.0, turn or 0.0, 0.0, 0.0]
        self.mask = [float(speed is not None), float(turn is not None), 0.0, 0.0]

    def frame(self, dt):
        """The newest 12 numbers, shaped exactly like the simulation's."""
        up, gyro, accel = self.hw.read_imu()
        counts = self.hw.encoder_counts()
        speed = (counts - self.last_counts) / COUNTS_PER_REV * 2 * math.pi / dt
        self.last_counts = counts
        values = ([-v / G for v in up] + [v / 5.0 for v in gyro] + [v / 10.0 for v in accel]
                  + [speed / 15.0] + self.last_action)
        return [clip(v, -OBS_LIMIT, OBS_LIMIT) for v in values]

    def step(self, dt=DT):
        """Read, think, act. Returns (drive, steer, bump chance, bumped)."""
        new = self.frame(dt)
        if not self.frames:
            self.frames = [new] * FRAMES  # no history yet: repeat the first
            self.history = [new] * BUMP_HISTORY
        else:
            self.frames = self.frames[1:] + [new]
            self.history = self.history[1:] + [new]
        observation = [v for f in self.frames for v in f]
        brain_in = (observation + [t / s for t, s in zip(self.target, GOAL_SCALE)]
                    + self.mask)
        wanted = drive_command(self.actor.forward(brain_in))
        action = [last + clip(w - last, -MAX_COMMAND_CHANGE, MAX_COMMAND_CHANGE)
                  for w, last in zip(wanted, self.last_action)]
        self.last_action = action
        self.hw.set_motor(action[0])
        self.hw.set_servo(action[1])

        chance = bump_probability(self.bump.forward([v for f in self.history for v in f]))
        self.bump_streak = self.bump_streak + 1 if chance > BUMP_THRESHOLD else 0
        return action[0], action[1], chance, self.bump_streak == BUMP_STEPS

    def features(self):
        """[speed rad/s, turn rad/s] the way the brain's goals measure them
        (averaged over the remembered frames)."""
        speed = sum(f[9] for f in self.frames) / len(self.frames) * 15.0
        turn = 0.0
        for f in self.frames:
            down = f[0:3]
            norm = math.sqrt(sum(v * v for v in down)) or 1.0
            turn += sum(-d / norm * g * 5.0 for d, g in zip(down, f[3:6]))
        return speed, turn / len(self.frames)

    def stop(self):
        self.hw.stop()
