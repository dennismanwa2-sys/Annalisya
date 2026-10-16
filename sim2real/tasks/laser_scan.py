"""Mapping by sight: the forward laser (VL53L0X) sweeps the room while the ball
rolls in small circles, like a one-beam lidar.

A pendulum ball can't spin in place: it turns by rolling with the pendulum
tilted, so a "scan" is one small circle (~45 cm across), or a "shuffle" (a
little forward, a little back, turning the same way: like a 3-point turn).
The laser looks forward along the heading, so one turn sweeps it all around.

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
# How to turn around for a scan (tested, Oct 15, 6 rooms):
#   circle:  speed 1.0, turn 1.2           -> 360 deg in 11.3 s, 45 cm across
#   shuffle: forward/back every 0.8 s at 2.5, turn 1.2 -> 360 deg in 5.0 s, 43 cm (worst 55)
# But a shuffle keeps speeding up and slowing down, so the pendulum leans and the
# laser sees the floor more: a shuffle scan kept 50 readings (37% thrown away),
# a circle 183 (20%). Circle by default; shuffle for tight spots.
SCAN_STYLES = {"circle": (1.0, 1.2, None), "shuffle": (2.5, 1.2, 0.8)}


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

    def __init__(self, ball, rng, match=True):
        self.ball = ball
        self.laser = Laser(ball.env.unwrapped, rng)
        self.height = ball.radius + LASER_MOUNT[2]
        robot = ball.env.unwrapped
        self.down = [robot.obs_names.index(f"gravity_{a}") for a in "xyz"]
        self.used = self.floor_rejected = 0
        self.steps = 0
        self.buffer = None
        self.match = match
        self.corrections = []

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
                if self.buffer is not None:   # during a scan: kept until it's matched
                    self.buffer.append((x, y, o.heading, reading))
                else:
                    self.ball.map.laser_ray(x, y, o.heading, reading, LASER_MAX)
                self.used += 1
            else:
                self.floor_rejected += 1
        return hit

    def scan(self, direction=1, style="circle"):
        """One full circle (by the heading estimate), then line the scan up with
        the map (correcting the position estimate) and add it. Returns True if
        it bumped."""
        last = self.ball.odometry.heading
        turned = 0.0  # added up step by step (the heading wraps around at +-180 degrees)
        self.buffer, bumped = [], False
        speed, turn, half = SCAN_STYLES[style]
        for k in range(round(15 / 0.02)):  # give up after 15 s
            if half is not None and (k // round(half / 0.02)) % 2:
                speed_now = -speed  # shuffle: back up (still turning the same way)
            else:
                speed_now = speed
            if self.step(*goal(speed=speed_now, turn=direction * turn)):
                self.ball.mark_bump()
                self.ball.back_off()
                bumped = True
                break
            heading = self.ball.odometry.heading
            turned += (heading - last + np.pi) % (2 * np.pi) - np.pi
            last = heading
            if abs(turned) >= 2 * np.pi:
                break
        rays, self.buffer = self.buffer, None
        if self.match:
            rays = self.line_up(rays)
        for x, y, heading, reading in rays:
            self.ball.map.laser_ray(x, y, heading, reading, LASER_MAX)
        return bumped

    def line_up(self, rays):
        """Scan matching: find the small shift and turn that puts this scan's
        hits on the walls the map already has. If it's clearly better than no
        change, correct the position estimate and the scan with it."""
        o = self.ball.odometry
        dx, dy, dturn = match_scan(self.ball.map, rays, (o.x, o.y), **MATCH_SETTINGS[self.match])
        if dx == dy == dturn == 0:
            return rays
        self.corrections.append((dx, dy, dturn))
        center = np.array([o.x, o.y])
        o.x, o.y = center + (dx, dy)
        o.heading += dturn
        if o.heading_offset is not None:
            o.heading_offset -= dturn
        return [moved(r, center, dx, dy, dturn) for r in rays]


def moved(ray, center, dx, dy, dturn):
    """A ray turned by dturn around `center`, then shifted by (dx, dy)."""
    x, y, heading, reading = ray
    c, s = np.cos(dturn), np.sin(dturn)
    px, py = x - center[0], y - center[1]
    return (center[0] + c * px - s * py + dx, center[1] + s * px + c * py + dy,
            heading + dturn, reading)


def wall_likeness(bump_map):
    """For every map square: 2 on a known wall, 1 next to one, 0.5 two away.
    Also returns how many wall squares the map has."""
    from brain.bump_map import WALL
    wall = (bump_map.state() == WALL).astype(np.float32)

    def grow(a):
        return np.maximum.reduce([a] + [np.roll(a, sh, ax) for ax in (0, 1) for sh in (-1, 1)])
    one = grow(wall)
    two = grow(one)
    return wall + 0.5 * one + 0.5 * two, int(wall.sum())


MATCH_SETTINGS = {  # True = the careful default
    True: {},
    "strict": {},
    "loose": {"max_turn_deg": 8, "min_hits": 12, "min_gain": 0.2, "ambiguity": None},
}


def match_scan(bump_map, rays, center, max_shift=0.15, max_turn_deg=5, min_hits=25, min_walls=25,
               min_gain=0.3, ambiguity=0.1):
    """Best (dx, dy, dturn) for a scan, or (0, 0, 0) when it isn't sure.
    Tries every turn from -5 to +5 degrees (1 degree steps; the motion
    sensor's heading is already good) and every shift up to 15 cm (2.5 cm
    steps). A wrong correction is worse than none, so it only corrects when:
      - the scan has enough hits and the map enough walls to compare,
      - the best fit is clearly better than no change, and
      - no clearly different correction fits almost as well (ambiguous)."""
    hits = np.array([(x + r * np.cos(h), y + r * np.sin(h)) for x, y, h, r in rays if r < LASER_MAX - 1e-6])
    likeness, walls = wall_likeness(bump_map)
    if len(hits) < min_hits or walls < min_walls:
        return 0.0, 0.0, 0.0
    shifts = np.arange(-max_shift, max_shift + 1e-9, 0.025)
    sx, sy = [a.ravel() for a in np.meshgrid(shifts, shifts)]
    rel = hits - center
    n, cell, origin = bump_map.n, bump_map.cell, bump_map.origin
    results = []  # (score, dx, dy, turn) for every candidate
    for turn in np.radians(np.arange(-max_turn_deg, max_turn_deg + 1)):
        c, s = np.cos(turn), np.sin(turn)
        p = np.stack([c * rel[:, 0] - s * rel[:, 1], s * rel[:, 0] + c * rel[:, 1]], 1) + center
        i = np.clip(np.floor((p[None, :, 0] + sx[:, None]) / cell).astype(int) + origin, 0, n - 1)
        j = np.clip(np.floor((p[None, :, 1] + sy[:, None]) / cell).astype(int) + origin, 0, n - 1)
        score = likeness[i, j].sum(axis=1)
        results.append(np.stack([score, sx, sy, np.full_like(sx, turn)], 1))
    results = np.concatenate(results)
    base = results[(np.abs(results[:, 3]) < 1e-9) & (np.abs(results[:, 1]) < 1e-9)
                   & (np.abs(results[:, 2]) < 1e-9), 0][0]
    k = int(np.argmax(results[:, 0]))
    score, dx, dy, turn = results[k]
    if score - base < min_gain * len(hits):
        return 0.0, 0.0, 0.0
    # Ambiguous? Another candidate >7.5 cm or >2 degrees away scoring nearly as well.
    far = (np.hypot(results[:, 1] - dx, results[:, 2] - dy) > 0.075) | \
          (np.abs(results[:, 3] - turn) > np.radians(2.5))
    if ambiguity is not None and far.any() and results[far, 0].max() > score - ambiguity * (score - base):
        return 0.0, 0.0, 0.0
    return float(dx), float(dy), float(turn)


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


def explore_by_sight(ball, seconds, rng, match=True, style="circle"):
    """Scan, roll to the nearest edge of what it has seen (planning around the
    walls it knows), scan again. Returns the number of bumps it felt.
    match: True / "strict" (careful scan matching), "loose", or False (none)."""
    scanner = Scanner(ball, rng, match=match)
    steps0 = round(seconds / 0.02)
    bumps = 0
    while scanner.steps < steps0:
        bumps += scanner.scan(direction=rng.choice([-1, 1]), style=style)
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
