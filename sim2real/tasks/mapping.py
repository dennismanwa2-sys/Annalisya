"""Mapping by touch: explore, bump into things, remember them, then avoid them.

Everything the ball decides here uses only what the real robot has: its sensors,
the goal brain (speed/turn goals), the learned bump sense, dead reckoning and
the map. The simulation's truth is only used to score it afterwards.

    Explorer:  roll forward; on a bump, mark the wall, back up, turn, go on.
    Navigator: plan a path on the map to a target spot and steer along it.
"""

import json
from collections import deque
from pathlib import Path

import numpy as np
import torch

from brain.bump import BumpDetector, touching
from brain.bump_map import BumpMap
from brain.odometry import DeadReckoning
from envs.memory import FrameStack
from envs.robot_env import make_ball_env
from tasks.sensor_goals import load_goal_brain

BUMP_THRESHOLD = 0.5
BUMP_STEPS = 3          # detector must agree this many steps in a row
APART_STEPS = 25        # scoring: touches less than 0.5 s apart are the same hit
ROLL_SPEED = 4.0        # rad/s of the drive motor (~0.35 m/s)


def goal(speed=None, turn=None):
    """A brain goal: only the given parts count."""
    target = np.array([speed or 0.0, turn or 0.0, 0.0, 0.0], np.float32)
    mask = np.array([speed is not None, turn is not None, 0, 0], np.float32)
    return target, mask


class Ball:
    """The robot as the mapping code sees it: one step at a time, it follows a
    goal and keeps its position estimate, bump sense and map up to date."""

    def __init__(self, brain_run="runs/goals_nolaser", bump_run="runs/bump", stage=3, seed=0,
                 furniture=False):
        _, goals, self.act = load_goal_brain(brain_run, stage=stage)
        self.env = FrameStack(make_ball_env(stage=stage, randomize=True, laser=False,
                                            random_start=not furniture, furniture=furniture,
                                            episode_seconds=3600),
                              goals.frames)
        robot = self.env.unwrapped
        self.frame = len(robot.obs_names)
        config = json.loads((Path(bump_run) / "config.json").read_text())
        self.detector = BumpDetector(config["obs_dim"])
        self.detector.load_state_dict(torch.load(Path(bump_run) / "detector.pt"))
        self.history = deque(maxlen=config["history"])
        self.odometry = DeadReckoning(robot.obs_names, goals.frames, robot.body.p.shell_radius)
        self.radius = robot.body.p.shell_radius
        self.map = BumpMap()
        self.seed = seed

    def start(self):
        """Put the ball at its start spot (same seed = same room, same spot)."""
        self.obs, info = self.env.reset(seed=self.seed)
        self.odometry.reset()
        self.history.clear()
        self.history.extend([self.obs[-self.frame:]] * self.history.maxlen)
        self.bump_streak = 0
        self.true_bumps = 0
        self.apart = APART_STEPS
        truth = info["privileged"]
        self.start_pos, self.start_heading = truth["position"][:2].copy(), truth["heading"]
        return truth

    def step(self, target, mask):
        """One 20 ms step. Returns True when the bump sense says "I hit something"."""
        self.obs, _, _, _, info = self.env.step(self.act(self.obs, target, mask))
        self.truth = info["privileged"]
        robot = self.env.unwrapped
        x, y, _ = self.odometry.update(self.obs, robot.body.imu_yaw(robot.model, robot.data))
        self.map.rolled_through(x, y)
        self.history.append(self.obs[-self.frame:])
        p = self.detector.probability(np.concatenate(self.history)[None])[0]
        self.bump_streak = self.bump_streak + 1 if p > BUMP_THRESHOLD else 0
        if touching(self.env):  # truth, for scoring only
            self.true_bumps += self.apart >= APART_STEPS
            self.apart = 0
        else:
            self.apart += 1
        return self.bump_streak == BUMP_STEPS

    def mark_bump(self, bump_map=None):
        """The wall is just past the shell, in the direction it was rolling."""
        o = self.odometry
        direction = 1.0 if o.speed >= 0 else -1.0
        reach = direction * (self.radius + 0.03)
        (bump_map or self.map).bumped(o.x + reach * np.cos(o.heading),
                                      o.y + reach * np.sin(o.heading))

    def back_off(self, steps=40):
        """Back away from what it hit (opposite to the way it was rolling)."""
        speed = -ROLL_SPEED if self.odometry.speed >= 0 else ROLL_SPEED
        for _ in range(steps):
            self.step(*goal(speed=speed, turn=0.0))

    # ---- truth helpers (scoring only) ----
    def to_map(self, world_xy):
        """World position -> the ball's map frame (start at 0,0 facing +x)."""
        c, s = np.cos(-self.start_heading), np.sin(-self.start_heading)
        d = np.asarray(world_xy) - self.start_pos
        return np.array([c * d[0] - s * d[1], s * d[0] + c * d[1]])

    def true_map_position(self):
        return self.to_map(self.truth["position"][:2])


def explore(ball, seconds, rng):
    """Roomba-style: roll straight; on a bump mark it, back up, turn, repeat."""
    steps, t = round(seconds / 0.02), 0
    bumps = 0
    while t < steps:
        hit = ball.step(*goal(speed=ROLL_SPEED, turn=0.0))
        t += 1
        if hit:
            bumps += 1
            ball.mark_bump()
            ball.back_off()
            turn = rng.uniform(0.8, 1.2) * rng.choice([-1, 1])
            for _ in range(int(rng.integers(30, 110))):  # turn 0.6-2.2 s
                ball.step(*goal(turn=turn))
            t += 40 + 110
    return bumps


def navigate(ball, target, use_map, max_seconds=30, reach_m=0.25):
    """Go to `target` (map frame). With use_map, plan around known walls (and
    keep adding the walls it bumps into); without, head straight for it and
    forget every bump. Returns (reached, seconds)."""
    plan_map = ball.map if use_map else BumpMap()
    path, replan_in = None, 0
    for t in range(round(max_seconds / 0.02)):
        o = ball.odometry
        here = np.array([o.x, o.y])
        if np.linalg.norm(ball.true_map_position() - target) < reach_m:
            return True, t * 0.02
        if replan_in <= 0:
            path = plan_map.plan(here, target) or [tuple(target)]
            replan_in = 100
        replan_in -= 1
        # Steer toward the first path point at least 25 cm ahead.
        aim = next((np.array(p) for p in path if np.linalg.norm(np.array(p) - here) > 0.25),
                   np.array(target))
        error = (np.arctan2(*(aim - here)[::-1]) - o.heading + np.pi) % (2 * np.pi) - np.pi
        if abs(error) > 0.8:
            hit = ball.step(*goal(turn=float(np.clip(1.5 * error, -1.2, 1.2))))
        else:
            hit = ball.step(*goal(speed=ROLL_SPEED, turn=float(np.clip(1.5 * error, -1.0, 1.0))))
        if hit:
            if use_map:
                ball.mark_bump()
            ball.back_off()
            replan_in = 0
    return False, max_seconds
