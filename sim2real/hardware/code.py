"""Sensor bring-up for the pendulum ball (CircuitPython on the Feather ESP32-S3).

Copy this file to the CIRCUITPY drive as code.py, then use the menu in
Thonny's Shell:
  1  I2C scan         which chips answer on the cable chain
  2  live view        all sensor values, 5 times a second (Ctrl+C to stop)
  3  sit still        10 s on the desk: noise and bias of every channel
  4  tilt             a few poses: which way each axis points
  5  distance         the laser at distances you measured with a ruler
  6  through plastic  the laser looking through the shell
  7  speed            how long each sensor takes to read
  8  heading          the chip's own heading: drift sitting still, and turns
  9  live heading     heading two ways, live, while you turn it (Ctrl+C to stop)
  10 brain speed      run the trained brain and bump sense: right answers? fast enough?
  11 motor check      motor driver, servo and encoder: found? which way? how fast?
  12 drive            the trained brain drives the ball; you give goals by typing
  13 wifi drive       the same, from the laptop over WiFi (scripts/remote.py)
  14 servo live       the servo swings slowly by itself; its angle shown live
  15 servo go to      type an angle, the servo goes there (find its exact middle)

On battery (no USB data connection for 3 s) it skips the menu and starts 13 by itself.

Needs the adafruit_bno08x and adafruit_vl53l0x libraries in CIRCUITPY/lib,
for 10-12: mlp.py and the brain folder (from scripts/export_brain.py), and for
11-14: robot.py (settings for your build are at its top), and for 13: remote.py.
"""

import json
import math
import time

import board
import busio

G = 9.80665
IMU_NAMES = ("gravity_x", "gravity_y", "gravity_z", "gyro_x", "gyro_y", "gyro_z",
             "accel_x", "accel_y", "accel_z")
KNOWN_CHIPS = {
    0x29: "VL53L0X distance laser",
    0x4A: "BNO085 motion sensor",
    0x4B: "BNO085 motion sensor (other address)",
    0x36: "battery monitor (built into the Feather)",
    0x0B: "battery monitor (built into the Feather)",
    0x5D: "SparkFun Qwiic motor driver",
}

i2c = busio.I2C(board.SCL, board.SDA, frequency=400_000)
sensors = {}


# ---------- starting and reading the sensors ----------

def imu():
    if "imu" not in sensors:
        from adafruit_bno08x import (BNO_REPORT_ACCELEROMETER, BNO_REPORT_GRAVITY,
                                     BNO_REPORT_GYROSCOPE)
        from adafruit_bno08x.i2c import BNO08X_I2C
        for attempt in range(3):
            try:
                chip = BNO08X_I2C(i2c)
                # A new reading every 20 ms, like the brain's steps. (Faster floods
                # the I2C bus: the Feather spends all its time reading packets.)
                for report in (BNO_REPORT_GRAVITY, BNO_REPORT_GYROSCOPE,
                               BNO_REPORT_ACCELEROMETER):
                    chip.enable_feature(report, 20_000)
                time.sleep(0.5)  # let the first readings arrive
                sensors["imu"] = chip
                break
            except Exception as error:
                print("  BNO085 didn't start (", error, ") - retrying")
                time.sleep(0.5)
        else:
            raise RuntimeError("BNO085 not responding: check the cables, then run 1 (scan)")
    return sensors["imu"]


def fast_imu(single_read=False):
    """The same BNO085, read with bno_fast.py (fewer I2C exchanges per message)."""
    key = "fast_imu_single" if single_read else "fast_imu"
    if key not in sensors:
        from bno_fast import FastBNO
        sensors[key] = FastBNO(imu(), single_read)
    return sensors[key]


def laser():
    if "laser" not in sensors:
        import adafruit_vl53l0x
        sensors["laser"] = adafruit_vl53l0x.VL53L0X(i2c)
    return sensors["laser"]


def read_imu():
    """9 numbers, same order and units as the simulation: gravity in g,
    gyro in rad/s, acceleration in m/s^2."""
    chip = imu()
    gx, gy, gz = chip.gravity
    wx, wy, wz = chip.gyro
    ax, ay, az = chip.acceleration
    return [gx / G, gy / G, gz / G, wx, wy, wz, ax, ay, az]


def read_quaternion():
    """The BNO085's own orientation estimate ("game rotation vector": gyro +
    accelerometer, no compass), as (x, y, z, w). Turned on the first time it's
    needed (options 8 and 9)."""
    chip = imu()
    if "heading" not in sensors:
        from adafruit_bno08x import BNO_REPORT_GAME_ROTATION_VECTOR
        chip.enable_feature(BNO_REPORT_GAME_ROTATION_VECTOR, 20_000)
        time.sleep(0.2)
        sensors["heading"] = True
    return chip.game_quaternion


def heading_since(q0, q):
    """Degrees turned around the vertical from orientation q0 to q
    (counter-clockwise seen from above = positive). Works however the board
    is mounted: it takes the turn in the world frame, not the chip's."""
    x0, y0, z0, w0 = q0
    x1, y1, z1, w1 = q
    # r = q * conjugate(q0): the rotation from q0 to q, in world axes
    rz = w1 * -z0 + z1 * w0 + x1 * -y0 - y1 * -x0
    rw = w1 * w0 - x1 * -x0 - y1 * -y0 - z1 * -z0
    return turned(0, math.degrees(2 * math.atan2(rz, rw)))


def turned(start, now):
    """Degrees from start to now, wrapped to -180..180."""
    return (now - start + 180) % 360 - 180


def steady_heading(q0, seconds=1.0):
    """Average heading since q0 over a second (it's sitting still)."""
    rows, _ = collect(seconds, lambda: heading_since(q0, read_quaternion()), period=0.02)
    first = rows[0]
    return first + sum(turned(first, h) for h in rows) / len(rows)


def read_distance():
    """Meters, or None when nothing is in range (the chip reports ~8.19 m)."""
    mm = laser().range
    return None if mm >= 8000 else mm / 1000


def collect(seconds, read, period=0.01):
    """Read every `period` seconds (100 times a second by default; reading
    faster would just repeat the sensor's last value). Returns the rows and
    how many reads failed (the BNO085 occasionally drops a packet)."""
    rows, failed = [], 0
    next_read = time.monotonic()
    end = next_read + seconds
    while next_read < end:
        while time.monotonic() < next_read:
            pass
        next_read += period
        try:
            rows.append(read())
        except Exception:
            failed += 1
    return rows, failed


# ---------- printing results ----------

def stats(values):
    values = [v for v in values if v is not None]
    if not values:
        return None
    mean = sum(values) / len(values)
    std = math.sqrt(sum((v - mean) ** 2 for v in values) / len(values))
    return mean, std, min(values), max(values), len(values)


def print_table(rows, names, seconds, failed):
    print(f"  {len(rows)} readings in {seconds} s ({len(rows) / seconds:.0f} per second),"
          f" {failed} failed")
    print(f"  {'channel':11}{'mean':>10}{'std':>10}{'min':>10}{'max':>10}")
    for i, name in enumerate(names):
        s = stats([row[i] for row in rows])
        if s is None:
            print(f"  {name:11}  nothing in range")
        else:
            print(f"  {name:11}{s[0]:10.4f}{s[1]:10.4f}{s[2]:10.4f}{s[3]:10.4f}")


def ask(prompt):
    return input("  " + prompt + " ").strip()


# ---------- the menu items ----------

def scan():
    while not i2c.try_lock():
        pass
    try:
        found = i2c.scan()
    finally:
        i2c.unlock()
    if not found:
        print("  Nothing found. Check the STEMMA QT cables are pushed all the way in.")
    for address in found:
        print(f"  0x{address:02X}  {KNOWN_CHIPS.get(address, 'unknown chip')}")


def live():
    print("  Ctrl+C to stop.")
    try:
        while True:
            try:
                values = read_imu()
                distance = read_distance()
            except Exception:
                continue  # a dropped packet: just try again
            print("  grav " + " ".join(f"{v:6.2f}" for v in values[0:3])
                  + " | gyro " + " ".join(f"{v:6.2f}" for v in values[3:6])
                  + " | accel " + " ".join(f"{v:6.2f}" for v in values[6:9])
                  + " | dist " + ("  none" if distance is None else f"{distance:5.3f}"))
            time.sleep(0.2)
    except KeyboardInterrupt:
        print()


def sit_still():
    ask("Put the BNO085 flat on the desk, chip side up, hands off. Enter to start.")
    print("  Measuring for 10 s - don't touch the desk...")
    rows, failed = collect(10, read_imu)
    print_table(rows, IMU_NAMES, 10, failed)


def tilt():
    poses = (
        "flat, chip side up",
        "propped up ~30 degrees on one side (note which edge is up)",
        "standing on a long edge",
        "standing on a short edge",
        "upside down",
    )
    for pose in poses:
        ask(f"Hold it {pose}, steady. Enter to measure.")
        rows, failed = collect(2, read_imu)
        print_table(rows, IMU_NAMES, 2, failed)
    ask("Flat again. Press Enter, then slowly turn it LEFT (counter-clockwise seen from above).")
    rows, failed = collect(2, read_imu)
    print_table(rows, IMU_NAMES, 2, failed)


def distances(what):
    print(f"  {what}")
    print("  For each test, type a label (e.g. '30cm' or 'ball vent 60cm'). Empty = done.")
    while True:
        label = ask("Label:")
        if not label:
            break
        rows, failed = collect(3, lambda: [read_distance()])
        print(f"  [{label}]")
        print_table(rows, ("distance",), 3, failed)


def speed():
    imu()
    laser()
    fast, single = fast_imu(), fast_imu(single_read=True)
    for name, read, count in (("BNO085 (library)", read_imu, 100),
                              ("BNO085 (fast reader)", fast.read, 100),
                              ("BNO085 (fast, 1 read)", single.read, 100),
                              ("VL53L0X", read_distance, 30)):
        failed = 0
        start = time.monotonic()
        for _ in range(count):
            try:
                read()
            except Exception:
                failed += 1
        ms = (time.monotonic() - start) / count * 1000
        print(f"  {name}: {ms:.1f} ms per reading ({1000 / max(ms, 0.01):.0f} per second),"
              f" {failed} of {count} failed")
    for name, reader in (("fast reader", fast), ("fast, 1 read", single)):
        g, w, a = reader.read()
        size = math.sqrt(sum(v * v for v in g))
        print(f"  {name}: gravity {size:.2f} m/s^2 (should be ~9.8), gyro "
              + " ".join(f"{v:+.2f}" for v in w) + f", {reader.packets} messages read")
    print("  (The brain needs a full set of readings every 20 ms. In the loop, reading")
    print("  waits 20 ms between calls, so it's a bit slower per call than here.)")


def heading():
    print("  Part 1: drift. Put the board flat, chip side up, and don't touch it")
    print("  or the desk for 5 minutes. (The real chip should drift < 1 degree.)")
    ask("Enter to start.")
    q0 = read_quaternion()
    start = steady_heading(q0)
    for minute in range(1, 11):
        time.sleep(29)
        drift = turned(start, steady_heading(q0))
        print(f"  {minute * 0.5:4.1f} min: {drift:+6.2f} degrees")
    print(f"  Drift: {drift / 5:+.2f} degrees per minute")

    print("\n  Part 2: turns. Push one edge of the board against something")
    print("  straight (a book or the laptop). Each time, lift it, turn it, and push")
    print("  it back against an edge, so every turn is exactly 90 degrees.")
    ask("Against the edge, hands off. Enter.")
    q0 = read_quaternion()
    for step, expect in (("Turn it 90 degrees LEFT (counter-clockwise), against an edge.", 90),
                         ("Another 90 LEFT.", 180),
                         ("Now spin it around 3 full times any way you like, wave it around, "
                          "tap it, then put it back the way it was after the last step.", 180),
                         ("Turn it 180 back to where it started.", 0)):
        ask(step + " Enter when it's sitting still.")
        now = steady_heading(q0)
        print(f"  reads {now:+7.1f} degrees (should be {expect:+4d}),"
              f" off by {turned(expect, now):+5.1f}")


def live_heading():
    """Two independent headings side by side: the chip's own (fused) one, and
    one we add up ourselves from the gyro. If they disagree, one is broken."""
    print("  Board flat, chip side up. Turn it slowly by hand and watch.")
    print("  chip = the BNO085's heading, gyro = turn rate added up here,")
    print("  up = which board axis points up (x, y or z, and its sign).")
    print("  Ctrl+C to stop.")
    chip = imu()
    q0 = read_quaternion()
    gyro_heading = 0.0
    last = next_print = time.monotonic()
    try:
        while True:
            try:
                q = read_quaternion()
                g = chip.gravity
                w = chip.gyro
            except Exception:
                continue  # a dropped packet: just try again
            now = time.monotonic()
            norm = math.sqrt(g[0] ** 2 + g[1] ** 2 + g[2] ** 2) or 1
            # The real chip's gravity points up (measurements.md).
            gyro_heading += math.degrees((w[0] * g[0] + w[1] * g[1] + w[2] * g[2]) / norm) * (now - last)
            last = now
            if now >= next_print:
                next_print = now + 0.25
                axis = max(range(3), key=lambda i: abs(g[i]))
                up = ("+" if g[axis] > 0 else "-") + "xyz"[axis]
                print(f"  chip {heading_since(q0, q):+7.1f}   gyro {turned(0, gyro_heading):+7.1f}"
                      f"   up {up}")
    except KeyboardInterrupt:
        print()


def brain_speed():
    import gc
    from mlp import MLP, bump_probability, drive_command, np
    print("  Loading the brains...")
    gc.collect()
    actor, bump = MLP("brain", "actor"), MLP("brain", "bump")
    checks = json.load(open("brain/check.json"))
    gc.collect()
    print(f"  ulab (fast math): {'yes' if np is not None else 'NOT FOUND - plain Python only'}")

    # 1. Same answers as on the laptop?
    worst_drive = worst_bump = 0.0
    for c in checks:
        drive = drive_command(actor.forward(c["actor_in"]))
        worst_drive = max([worst_drive] + [abs(a - b) for a, b in zip(drive, c["drive"])])
        worst_bump = max(worst_bump, abs(bump_probability(bump.forward(c["bump_in"])) - c["bump"]))
    ok = worst_drive < 0.001 and worst_bump < 0.001
    print(f"  Answers vs. the laptop: motor commands off by {worst_drive:.6f},"
          f" bump chance off by {worst_bump:.6f} -> {'MATCH' if ok else 'DIFFERENT!'}")

    # 2. How long does each take?
    def ms(run, x, times):
        start = time.monotonic_ns()
        for _ in range(times):
            run(x)
        return (time.monotonic_ns() - start) / times / 1e6

    x_actor, x_bump = checks[0]["actor_in"], checks[0]["bump_in"]
    rows = []
    if np is not None:
        rows.append(("brain (ulab)", ms(actor.forward, x_actor, 200)))
        rows.append(("bump sense (ulab)", ms(bump.forward, x_bump, 200)))
    rows.append(("brain (plain Python)", ms(actor.forward_plain, x_actor, 5)))
    rows.append(("bump sense (plain Python)", ms(bump.forward_plain, x_bump, 5)))
    try:
        def like_the_loop(reader):
            total = 0
            for _ in range(50):
                time.sleep(0.02)  # messages pile up for one step, like in the real loop
                start = time.monotonic_ns()
                reader.read()
                total += time.monotonic_ns() - start
            return total / 50 / 1e6

        two, one = like_the_loop(fast_imu()), like_the_loop(fast_imu(single_read=True))
        rows.append(("BNO085, 2 reads per message", two))
        rows.append(("BNO085, 1 read per message", one))
        rows.append(("reading the BNO085 (fast)", min(two, one)))
    except Exception as error:
        print("  (BNO085 not read:", error, ")")
    for name, t in rows:
        print(f"  {name:28}{t:8.2f} ms")
    fast = {name: t for name, t in rows}
    path = "ulab" if np is not None else "plain Python"
    total = (fast[f"brain ({path})"] + fast[f"bump sense ({path})"]
             + fast.get("reading the BNO085 (fast)", 0))
    print(f"  One full step (read + brain + bump sense): {total:.1f} ms of the 20 ms budget"
          f" -> {'FITS' if total < 20 else 'TOO SLOW'}")


def motor_check():
    import robot
    hw = robot.FeatherHardware(i2c, fast_imu(), need_motor=False)
    print("  Motor driver:", "found" if hw.motor else "NOT FOUND (check its QT cable, run 1)")
    try:
        ask("Servo: watch its arm. Enter to start.")
        for name, command in (("center", 0.0), ("steer +1", 1.0), ("steer -1", -1.0),
                              ("center", 0.0)):
            hw.set_servo(command)
            time.sleep(1.0)
            up, _, _ = hw.read_imu()
            print(f"  {name:9} gravity_y {up[1] / G:+.2f}")
        print("  If the BNO085 rides on the pendulum: gravity_y should go NEGATIVE at")
        print("  steer +1. If it goes positive, set STEER_SIGN = -1 in robot.py.")
        if not hw.motor:
            return
        ask("Motor: hold the ball (or the frame) off the ground. Enter to start.")

        def spin(command, seconds):
            hw.set_motor(command)
            time.sleep(seconds - 0.5)
            start, t0 = hw.encoder_counts(), time.monotonic()
            time.sleep(0.5)
            counts = hw.encoder_counts() - start
            return counts / robot.COUNTS_PER_REV * 2 * math.pi / (time.monotonic() - t0)

        for command, seconds in ((0.3, 1.5), (1.0, 2.0), (-0.3, 1.5)):
            speed = spin(command, seconds)
            print(f"  command {command:+.1f}: encoder speed {speed:+6.2f} rad/s")
            hw.set_motor(0.0)
            time.sleep(0.5)
        print("  Command +0.3 should read a POSITIVE speed (else set ENCODER_SIGN = -1),")
        print("  and spin the shell so the ball would roll toward the BNO085's x arrow")
        print("  (else set DRIVE_SIGN = -1). The simulation expects about 15 rad/s at +1.0.")
    finally:
        hw.stop()


def drive():
    import supervisor
    import sys

    import robot
    print("  Loading the brain...")
    ball = robot.Robot(robot.FeatherHardware(i2c, fast_imu()))
    print("  Type a letter, then Enter:  w faster   s slower   a left   d right")
    print("                              x stop     q quit     (60 s max)")
    ask("Ball on the floor, room to roll. Enter to start.")
    speed_goal, turn_goal, bumps, slow_steps, tipped = 0.0, 0.0, 0, 0, 0
    start = last = time.monotonic_ns()
    next_print = start
    try:
        while time.monotonic_ns() - start < 60_000_000_000:
            while supervisor.runtime.serial_bytes_available:
                key = sys.stdin.read(1).lower()
                if key == "q":
                    return
                speed_goal += {"w": 1.0, "s": -1.0}.get(key, 0.0)
                turn_goal += {"a": 0.3, "d": -0.3}.get(key, 0.0)
                if key == "x":
                    speed_goal = turn_goal = 0.0
                speed_goal = robot.clip(speed_goal, -8.0, 8.0)
                turn_goal = robot.clip(round(turn_goal, 1), -1.2, 1.2)
                ball.goal(speed=speed_goal, turn=turn_goal)
            now = time.monotonic_ns()
            dt = max((now - last) / 1e9, 0.005)
            last = now
            drive_cmd, steer_cmd, chance, bumped = ball.step(dt)
            if bumped:  # feel a bump: stop, and wait for the next order
                bumps += 1
                speed_goal = turn_goal = 0.0
                ball.goal(speed=0.0, turn=0.0)
                print("  BUMP! stopped. (w to go again)")
            up_z = -ball.frames[-1][2]
            tipped = tipped + 1 if up_z < 0.3 else 0
            if tipped > 25:
                print("  Tipped over: stopping.")
                return
            used = (time.monotonic_ns() - now) / 1e6
            slow_steps += used > 20
            if now >= next_print:
                next_print = now + 500_000_000
                speed, turn = ball.features()
                print(f"  goal speed {speed_goal:+.0f} turn {turn_goal:+.1f} | "
                      f"now speed {speed:+5.1f} turn {turn:+5.2f} | "
                      f"motor {drive_cmd:+.2f} steer {steer_cmd:+.2f} | "
                      f"bump {chance:.2f} | step {used:4.1f} ms")
            rest = 0.02 - (time.monotonic_ns() - now) / 1e9  # one step every 20 ms
            if rest > 0:
                time.sleep(rest)  # (sleeping lets WiFi and USB do their work)
    except KeyboardInterrupt:
        pass
    finally:
        ball.stop()
        print(f"  Stopped. Bumps felt: {bumps}. Steps over 20 ms: {slow_steps}.")


def battery_reader():
    """The Feather's battery gauge (MAX17048), or None if its library is missing
    (circup install adafruit_max1704x)."""
    try:
        import adafruit_max1704x
        gauge = adafruit_max1704x.MAX17048(i2c)
        return lambda: gauge.cell_voltage
    except Exception:
        return None


COLORS = {"off": (0, 0, 0), "yellow": (40, 25, 0), "green": (0, 40, 0),
          "blue": (0, 0, 50), "red": (60, 0, 0)}


def status_light():
    """The Feather's built-in colored light, without any library."""
    import digitalio
    import neopixel_write
    if hasattr(board, "NEOPIXEL_POWER"):
        power = digitalio.DigitalInOut(board.NEOPIXEL_POWER)
        power.switch_to_output(True)
        sensors["light_power"] = power
    pixel = digitalio.DigitalInOut(board.NEOPIXEL)
    pixel.switch_to_output()
    sensors["light"] = pixel

    def show(color):
        r, g, b = COLORS[color]
        neopixel_write.neopixel_write(pixel, bytearray([g, r, b]))
    return show


class HandScan:
    """For remote.serve: the laser's distance and the BNO085's heading, for a
    hand scan (scripts/hand_scan.py). Modes: "normal" (~30 readings a second,
    the default chip settings) and "long" (~5 a second; slower and more
    sensitive, reaches farther)."""

    def __init__(self, fast):
        self.fast = fast  # the bno_fast reader the Feather is already using

    def start(self, mode):
        from adafruit_bno08x import BNO_REPORT_GAME_ROTATION_VECTOR
        imu().enable_feature(BNO_REPORT_GAME_ROTATION_VECTOR, 20_000)  # bno_fast reads it
        chip = laser()
        try:
            chip.stop_continuous()
        except Exception:
            pass
        if mode == "long":
            chip.signal_rate_limit = 0.1
            chip.measurement_timing_budget = 200_000
        else:
            chip.signal_rate_limit = 0.25
            chip.measurement_timing_budget = 33_000
        chip.start_continuous()
        self.q0 = None

    def read(self):
        q = self.fast.quaternion
        chip = laser()
        if q is None or not getattr(chip, "data_ready", True):
            return None
        mm = chip.range
        if self.q0 is None:
            self.q0 = q
        return heading_since(self.q0, q), (mm / 1000 if mm < 8000 else -1.0)

    def stop(self):
        try:
            laser().stop_continuous()
        except Exception:
            pass


def wifi_drive():
    """Status light: yellow = starting, green = WiFi up (waiting for the laptop),
    blue = laptop connected, blinking red = something went wrong."""
    import remote
    import robot
    try:
        light = status_light()
    except Exception:
        light = lambda color: None  # noqa: E731
    light("yellow")
    try:
        try:
            scanner = HandScan(fast_imu())
            laser()  # is it plugged in?
        except Exception as error:
            print("  (no hand scan:", error, ")")
            scanner = None
        remote.serve(robot.FeatherHardware(i2c, fast_imu(), need_motor=False), battery_reader(),
                     light=light, scanner=scanner)
    except Exception as error:
        print("  Error:", error)
        for _ in range(30):  # blink red for a minute, then give up
            light("red")
            time.sleep(1)
            light("off")
            time.sleep(1)
        raise


_servo = None


def servo_at(angle):
    """Send the servo to an angle (90 = middle) and keep it there."""
    global _servo
    import pwmio
    import robot
    if _servo is None:
        _servo = pwmio.PWMOut(getattr(board, robot.SERVO_PIN), frequency=50)
    _servo.duty_cycle = int((1500 + (angle - 90) / 90 * 1000) / 20000 * 65535)


def servo_line(angle):
    """One live line: the angle and where it is between -35 and +35."""
    spot = int((angle - 55) / 70 * 28 + 0.5)
    spot = max(0, min(28, spot))
    bar = ["-"] * 29
    bar[14] = "|"
    bar[spot] = "O"
    return f"  servo {angle:5.1f}   ({angle - 90:+5.1f} from the middle)   left [" + "".join(bar) + "] right"


def servo_live():
    print("  Wiring: brown -> GND, red -> BAT (battery in), orange -> pin 9.")
    print("  The servo swings slowly left and right by itself. Ctrl+C to stop:")
    print("  it then goes to the middle (90) and stays there.")
    t0 = time.monotonic()
    try:
        step = 0
        while True:  # move it 50 times a second (like the brain), show it 10 times
            angle = 90 + 35 * math.sin((time.monotonic() - t0) * 0.8)
            servo_at(angle)
            if step % 5 == 0:
                print(servo_line(angle))
            step += 1
            time.sleep(0.02)
    except KeyboardInterrupt:
        servo_at(90)
        print()
        print(servo_line(90))
        print("  Holding the middle. You can push the arm on now (long arms along")
        print("  the servo's long side), then use 15 to find the exact middle.")


def servo_go_to():
    print("  Type a number and press Enter: the servo goes there and stays.")
    print("  90 is the middle; the ball steers between 55 and 125.")
    print("  Finding the exact middle: try 90, then 91, 89 ... until the arm is")
    print("  perfectly straight. Press Enter with nothing typed to stop.")
    angle = 90
    servo_at(angle)
    print(servo_line(angle))
    while True:
        text = ask("angle:")
        if not text:
            break
        try:
            angle = max(55.0, min(125.0, float(text)))
        except ValueError:
            print("  Type a number like 90.")
            continue
        servo_at(angle)
        print(servo_line(angle))
    print(f"  Last angle: {angle:g}. If the arm was straight there, put this in robot.py:")
    print(f"  SERVO_CENTER_DEG = {angle:g}")


MENU = (
    ("I2C scan", scan),
    ("live view", live),
    ("sit still", sit_still),
    ("tilt", tilt),
    ("distance", lambda: distances(
        "Point the laser at a wall. Measure the distance with a ruler from the laser chip.")),
    ("through plastic", lambda: distances(
        "Hold the plastic ~5 cm in front of the laser (like inside the ball), then a wall behind.")),
    ("speed", speed),
    ("heading", heading),
    ("live heading", live_heading),
    ("brain speed", brain_speed),
    ("motor check", motor_check),
    ("drive", drive),
    ("wifi drive", wifi_drive),
    ("servo live", servo_live),
    ("servo go to", servo_go_to),
)

import supervisor  # noqa: E402

try:  # WiFi file updates (settings.toml + scripts/upload.py): show the address
    import wifi
    if wifi.radio.ipv4_address:
        print("WiFi file updates: this Feather is at", wifi.radio.ipv4_address,
              "(python -m scripts.upload --host %s ...)" % wifi.radio.ipv4_address)
except Exception:
    pass

# On battery there's no one to read the menu: drive over WiFi instead. Give a
# laptop 3 s to connect first (with the battery in, the Feather can start up
# before the laptop has noticed it).
for _ in range(30):
    if supervisor.runtime.usb_connected:
        break
    time.sleep(0.1)
else:
    wifi_drive()

while True:
    print("\n=== Ball sensor tests ===")
    for number, (name, _) in enumerate(MENU, 1):
        print(f"  {number}  {name}")
    choice = ask("Pick a number:")
    if choice.isdigit() and 1 <= int(choice) <= len(MENU):
        action = MENU[int(choice) - 1][1]
        if _servo is not None and action not in (servo_live, servo_go_to):
            _servo.deinit()  # free pin 9 for the robot code
            _servo = None
        try:
            action()
        except Exception as error:
            print("  Error:", error)
