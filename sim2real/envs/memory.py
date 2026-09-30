"""Short-term memory: the brain sees its last few observations at once.

With randomized physics, one snapshot can't tell a heavy ball from a slippery
floor. A short history can ("I pushed hard and barely sped up").
"""

from collections import deque

import gymnasium as gym
import numpy as np


class FrameStack(gym.Wrapper):
    def __init__(self, env, frames=4):
        super().__init__(env)
        self.frames = deque(maxlen=frames)
        low = np.tile(env.observation_space.low, frames)
        high = np.tile(env.observation_space.high, frames)
        self.observation_space = gym.spaces.Box(low, high, dtype=np.float32)

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.frames.extend([obs] * self.frames.maxlen)  # no history yet: repeat the first
        return np.concatenate(self.frames), info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self.frames.append(obs)
        return np.concatenate(self.frames), reward, terminated, truncated, info
