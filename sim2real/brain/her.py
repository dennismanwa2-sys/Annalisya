"""Replay memory for goals, with hindsight.

"Roll at 6 rad/s" -- but the ball only managed 3. A failure for that goal, but
a perfect example of how to reach "roll at 3 rad/s". When sampling, half the
time we swap the goal for one the robot actually reached a little later in the
same episode, so every experience teaches something (Hindsight Experience
Replay). Rewards are computed at sample time, so this costs nothing extra.
"""

import numpy as np
import torch


class GoalReplayBuffer:
    def __init__(self, obs_dim, act_dim, capacity, n_features):
        self.obs = np.zeros((capacity, obs_dim), np.float32)
        self.act = np.zeros((capacity, act_dim), np.float32)
        self.next_obs = np.zeros((capacity, obs_dim), np.float32)
        self.achieved = np.zeros((capacity, n_features), np.float32)  # features of next_obs
        self.target = np.zeros((capacity, n_features), np.float32)
        self.mask = np.zeros((capacity, n_features), np.float32)
        self.episode = np.zeros(capacity, np.int64)
        self.capacity, self.size = capacity, 0

    def add(self, obs, act, next_obs, achieved, target, mask, episode):
        i = self.size  # capacity = all training steps, so it never wraps around
        self.obs[i], self.act[i], self.next_obs[i] = obs, act, next_obs
        self.achieved[i], self.target[i], self.mask[i] = achieved, target, mask
        self.episode[i] = episode
        self.size += 1

    def sample(self, batch, as_goal, relabel=0.5, max_ahead=50):
        """as_goal(achieved, mask) turns what was reached into a goal of the same
        kind, or returns None for "not a usable goal, keep the original" (see
        SensorGoals.hindsight_target)."""
        i = np.random.randint(0, self.size, batch)
        target, mask = self.target[i].copy(), self.mask[i]
        # Hindsight: for some samples, use what was reached 1..max_ahead steps later.
        j = i + np.random.randint(1, max_ahead + 1, batch)
        swap = (np.random.random(batch) < relabel) & (j < self.size)
        swap[swap] &= self.episode[j[swap]] == self.episode[i[swap]]
        new_target, usable = as_goal(self.achieved[j[swap]], mask[swap])
        rows = np.flatnonzero(swap)[usable]
        target[rows] = new_target[usable]
        return i, target, mask

    def tensors(self, i):
        return torch.as_tensor(self.obs[i]), torch.as_tensor(self.act[i]), \
            torch.as_tensor(self.next_obs[i])
