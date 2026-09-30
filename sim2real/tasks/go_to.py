"""Task: roll to a randomly placed target spot.

A task is a Gymnasium Wrapper around RobotEnv. It adds the reward, adds what the
brain needs to know about the goal to the observation, and can end the episode.
The body, world and sensors don't know tasks exist.

Where the goal numbers come from on the real robot: an overhead camera tracking
the ball (Phase 7) tells it how far away the target is and in which direction.
"""

import json
import math
from pathlib import Path

import gymnasium as gym
import numpy as np

from envs.robot_env import OBS_LIMIT

PROGRESS_REWARD = 10.0  # per meter of getting closer
SUCCESS_REWARD = 10.0   # once, on arrival


class GoToTarget(gym.Wrapper):
    def __init__(self, env, min_distance=1.0, max_distance=3.0, reach_radius=0.2):
        super().__init__(env)
        self.min_distance = min_distance
        self.max_distance = max_distance
        self.reach_radius = reach_radius
        n = env.observation_space.shape[0] + 3
        self.observation_space = gym.spaces.Box(-OBS_LIMIT, OBS_LIMIT, (n,), np.float32)

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        rng = self.np_random
        angle = rng.uniform(-math.pi, math.pi)
        distance = rng.uniform(self.min_distance, self.max_distance)
        start = info["privileged"]["position"][:2]
        self.target = start + distance * np.array([math.cos(angle), math.sin(angle)])
        self.last_distance = distance
        return self._with_goal(obs, info), info

    def step(self, action):
        obs, _, terminated, truncated, info = self.env.step(action)
        distance = self._distance(info)
        reward = PROGRESS_REWARD * (self.last_distance - distance)
        self.last_distance = distance

        success = distance < self.reach_radius
        if success:
            reward += SUCCESS_REWARD
            terminated = True
        info["is_success"] = success
        return self._with_goal(obs, info), reward, terminated, truncated, info

    def _distance(self, info):
        return float(np.linalg.norm(self.target - info["privileged"]["position"][:2]))

    def _with_goal(self, obs, info):
        """Add [distance / max_distance, cos(bearing), sin(bearing)] to the observation.

        Bearing is the target's direction relative to where the robot faces,
        so "target straight ahead" always looks the same, whichever way it faces.
        """
        truth = info["privileged"]
        to_target = self.target - truth["position"][:2]
        bearing = math.atan2(to_target[1], to_target[0]) - truth["heading"]
        goal = [self._distance(info) / self.max_distance, math.cos(bearing), math.sin(bearing)]
        return np.concatenate([obs, np.clip(goal, -OBS_LIMIT, OBS_LIMIT)]).astype(np.float32)


def make_go_to_env(memory=1, **kwargs):
    """Ball + go-to task. memory > 1 shows the brain its last `memory` observations."""
    from envs.memory import FrameStack
    from envs.robot_env import make_ball_env
    env = GoToTarget(make_ball_env(**kwargs))
    return FrameStack(env, memory) if memory > 1 else env


def env_for_brain(model_path):
    """Rebuild the environment a saved brain was trained in (from its config.json)."""
    model_path = Path(model_path)
    for folder in (model_path.parent, model_path.parent.parent):  # run dir or checkpoints/
        if (folder / "config.json").exists():
            config = json.loads((folder / "config.json").read_text())
            return make_go_to_env(memory=config.get("memory", 1),
                                  randomize=config.get("randomize", False))
    return make_go_to_env()  # runs from before Phase 5B
