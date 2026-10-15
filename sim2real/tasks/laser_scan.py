"""Mapping by sight: the forward laser (VL53L0X) sweeps the room while the ball
rolls in small circles, like a one-beam lidar.

A pendulum ball can't spin in place: it turns by rolling with the pendulum
tilted, so a "scan" is one small circle (~35 cm across). The laser looks
forward along the heading, so one circle sweeps it all the way around.

The laser is modeled as it's mounted on the real robot: on the pendulum's
front plate, 4.5 cm below the axle and 1.5 cm to the side, looking out through
the shell, good to about 1 m. When the pendulum leans forward (speeding up,
slowing down) the beam tips down and can hit the floor, which would look like
a wall: readings are thrown away when the motion sensor says the beam is
tipped enough to reach the floor within what it measured.

Everything decided here uses only what the real robot has (laser, motion
sensor, dead reckoning, the map); the simulation's truth is only for scoring.
"""

import mujoco
import numpy as np

from bodies.pendulum_ball import LASER_SEES, SHELL_BODY
from tasks.mapping import ROLL_SPEED, goal

LASER_MOUNT = np.array([0.0375, 0.015, -0.045])   # m, in the pendulum's frame (frame design)
LASER_MAX = 1.0                                   # m, what it reached through the shell (tests)
FLOOR_MARGIN = 0.6                                # keep readings shorter than 60% of where the floor could be
SCAN_SPEED, SCAN_TURN = 1.5, 0.9                  # rad/s motor, rad/s turning: a ~35 cm circle


class Laser:
    """The real VL53L0X as the simulation sees it: a reading every other 20 ms
    step, a few mm of noise growing with distance, a small calibration error,
    and now and then a dropout (reads 'nothing')."""

    def __init__(self, robot, rng, scale_error=0.03):
        self.robot, self.rng = robot, rng
        self.scale = 1.0 + rng.uniform(-scale_error, scale_error)
        self.pendulum = robot.model.body("pendulum").id
        self.exclude = robot.model.body(SHELL_BODY).id
        self.tick = 0

    def read(self):
        """Distance in m (LASER_MAX = nothing in range), or None between readings."""
        self.tick += 1
        if self.tick % 2:
            return None
        m, d = self.robot.model, self.robot.data
        rot = d.xmat[self.pendulum].reshape(3, 3)
        start = d.xpos[self.pendulum] + rot @ LASER_MOUNT
        hit = mujoco.mj_ray(m, d, start, rot[:, 0], LASER_SEES, 1, self.exclude,
                            np.zeros(1, np.int32))
        if hit < 0 or self.rng.random() < 0.03:
            return LASER_MAX
        hit = hit * self.scale + self.rng.normal(0, 0.003 + 0.02 * hit)
        return float(np.clip(hit, 0.03, LASER_MAX))


def floor_reach(down, height):
    """How far ahead the beam would hit the floor, from the motion sensor's
    'down' direction (in the pendulum's frame; the beam looks along +x)."""
    down = np.asarray(down, float) / (np.linalg.norm(down) + 1e-9)
    tip = down[0]  # sin of how far the beam points down
    return height / tip if tip > 1e-3 else np.inf


class Scanner:
    """Adds laser readings to the ball's map as it moves."""

    def __init__(self, ball, rng):
        self.ball = ball
        self.laser = Laser(ball.env.unwrapped, rng)
        self.height = ball.radius + LASER_MOUNT[2]
        robot = ball.env.unwrapped
        self.down = [robot.obs_names.index(f"gravity_{a}") for a in "xyz"]
        self.used = self.floor_rejected = 0
        self.steps = 0

    def step(self, target, mask):
        hit = self.ball.step(target, mask)
        self.steps += 1
        reading = self.laser.read()
        if reading is not None:
            # The motion sensor lags the real lean a little: use the most
            # tipped of its last 4 readings, and keep a margin.
            frames = self.ball.obs.reshape(-1, self.ball.frame)
            reach = min(floor_reach(f[self.down], self.height) for f in frames)
            if reading >= LASER_MAX or reading < FLOOR_MARGIN * reach:
                o = self.ball.odometry
                c, s = np.cos(o.heading), np.sin(o.heading)
                x = o.x + c * LASER_MOUNT[0] - s * LASER_MOUNT[1]
                y = o.y + s * LASER_MOUNT[0] + c * LASER_MOUNT[1]
                self.ball.map.laser_ray(x, y, o.heading, reading, LASER_MAX)
                self.used += 1
            else:
                self.floor_rejected += 1
        return hit

    def scan(self, direction=1):
        """One full circle (by the heading estimate). Returns True if it bumped."""
        start = self.ball.odometry.heading
        for _ in range(round(15 / 0.02)):  # give up after 15 s
            if self.step(*goal(speed=SCAN_SPEED, turn=direction * SCAN_TURN)):
                self.ball.mark_bump()
                self.ball.back_off()
                return True
            if abs(self.ball.odometry.heading - start) >= 2 * np.pi:
                return False
        return False


def frontier(ball, here, min_gap=0.6):
    """Nearest open-floor square next to unknown floor (where to look next),
    at least min_gap away so it actually moves."""
    from brain.bump_map import FREE, UNKNOWN
    state = ball.map.state()
    free = state == FREE
    unknown = state == UNKNOWN
    edge = free & (np.roll(unknown, 1, 0) | np.roll(unknown, -1, 0) |
                   np.roll(unknown, 1, 1) | np.roll(unknown, -1, 1))
    cells = np.argwhere(edge)
    if len(cells) == 0:
        return None
    points = np.array([ball.map.center(i, j) for i, j in cells])
    d = np.linalg.norm(points - here, axis=1)
    d[d < min_gap] = np.inf
    k = int(np.argmin(d))
    return None if not np.isfinite(d[k]) else points[k]


def explore_by_sight(ball, seconds, rng):
    """Scan, roll to the nearest edge of what it has seen (planning around the
    walls it knows), scan again. Returns the number of bumps it felt."""
    scanner = Scanner(ball, rng)
    steps0 = round(seconds / 0.02)
    bumps = 0
    while scanner.steps < steps0:
        bumps += scanner.scan(direction=rng.choice([-1, 1]))
        o = ball.odometry
        here = np.array([o.x, o.y])
        target = frontier(ball, here)
        if target is None:
            target = here + rng.uniform(-1, 1, 2)
        path, leg = ball.map.plan(here, target) or [tuple(target)], 0
        while leg < 400 and scanner.steps < steps0:  # up to 8 s per leg
            o = ball.odometry
            here = np.array([o.x, o.y])
            if np.linalg.norm(here - target) < 0.2:
                break
            aim = next((np.array(p) for p in path if np.linalg.norm(np.array(p) - here) > 0.25),
                       np.array(target))
            error = (np.arctan2(*(aim - here)[::-1]) - o.heading + np.pi) % (2 * np.pi) - np.pi
            speed = None if abs(error) > 0.8 else ROLL_SPEED
            if scanner.step(*goal(speed=speed, turn=float(np.clip(1.5 * error, -1.2, 1.2)))):
                bumps += 1
                ball.mark_bump()
                ball.back_off()
                break
            leg += 1
    return bumps, scanner
