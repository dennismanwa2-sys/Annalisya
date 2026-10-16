"""Soft Actor-Critic, written out in full so rewards can be computed fresh.

Why our own instead of Stable-Baselines3: curiosity rewards change as the world
model learns. An old memory that was "surprising" last hour may be boring now.
So we don't store rewards in the replay buffer; we ask a reward function for
them every time we sample a batch.
"""

import copy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def mlp(n_in, n_out, hidden):
    layers, size = [], n_in
    for h in hidden:
        layers += [nn.Linear(size, h), nn.ReLU()]
        size = h
    return nn.Sequential(*layers, nn.Linear(size, n_out))


class Actor(nn.Module):
    """The brain that goes on the robot: observation in, motor commands out."""

    def __init__(self, obs_dim, act_dim, hidden=(64, 64)):
        super().__init__()
        self.net = mlp(obs_dim, 2 * act_dim, hidden)

    def forward(self, obs, deterministic=False):
        mean, log_std = self.net(obs).chunk(2, dim=-1)
        if deterministic:
            return torch.tanh(mean), None
        std = log_std.clamp(-5, 2).exp()
        raw = mean + std * torch.randn_like(mean)
        action = torch.tanh(raw)  # squash into -1..1
        # log-probability of the action, corrected for the tanh squashing
        log_prob = (-0.5 * ((raw - mean) / std) ** 2 - std.log() - 0.5 * np.log(2 * np.pi)
                    - torch.log(1 - action ** 2 + 1e-6)).sum(-1)
        return action, log_prob


class ReplayBuffer:
    """Everything the robot has experienced: (obs, action, next_obs)."""

    def __init__(self, obs_dim, act_dim, capacity):
        self.obs = np.zeros((capacity, obs_dim), np.float32)
        self.act = np.zeros((capacity, act_dim), np.float32)
        self.next_obs = np.zeros((capacity, obs_dim), np.float32)
        self.capacity, self.size, self.pos = capacity, 0, 0

    def add(self, obs, act, next_obs):
        self.obs[self.pos], self.act[self.pos], self.next_obs[self.pos] = obs, act, next_obs
        self.pos = (self.pos + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, *shape):
        i = np.random.randint(0, self.size, shape)
        return (torch.as_tensor(self.obs[i]), torch.as_tensor(self.act[i]),
                torch.as_tensor(self.next_obs[i]))


class SAC:
    def __init__(self, obs_dim, act_dim, actor_hidden=(64, 64), critic_hidden=(256, 256),
                 lr=3e-4, gamma=0.99, tau=0.005):
        self.actor = Actor(obs_dim, act_dim, actor_hidden)
        self.critics = nn.ModuleList(mlp(obs_dim + act_dim, 1, critic_hidden) for _ in range(2))
        self.target_critics = copy.deepcopy(self.critics)
        self.log_alpha = torch.zeros(1, requires_grad=True)  # exploration strength
        self.target_entropy = -act_dim
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=lr)
        self.critic_opt = torch.optim.Adam(self.critics.parameters(), lr=lr)
        self.alpha_opt = torch.optim.Adam([self.log_alpha], lr=lr)
        self.gamma, self.tau = gamma, tau

    @torch.no_grad()
    def act(self, obs, deterministic=False):
        action, _ = self.actor(torch.as_tensor(obs).unsqueeze(0), deterministic)
        return action[0].numpy()

    def _q(self, critics, obs, act):
        x = torch.cat([obs, act], dim=-1)
        return [c(x).squeeze(-1) for c in critics]

    def update(self, obs, act, reward, next_obs):
        """One learning step. There are no 'episode over' flags: the robot's life
        just continues, and time limits aren't real endings."""
        alpha = self.log_alpha.exp().detach()

        # Critics: learn how good (obs, act) is = reward now + discounted future.
        with torch.no_grad():
            next_act, next_logp = self.actor(next_obs)
            next_q = torch.min(*self._q(self.target_critics, next_obs, next_act))
            target = reward + self.gamma * (next_q - alpha * next_logp)
        q1, q2 = self._q(self.critics, obs, act)
        critic_loss = F.mse_loss(q1, target) + F.mse_loss(q2, target)
        self.critic_opt.zero_grad()
        critic_loss.backward()
        self.critic_opt.step()

        # Actor: pick actions the critics like, while staying a bit random.
        new_act, logp = self.actor(obs)
        actor_loss = (alpha * logp - torch.min(*self._q(self.critics, obs, new_act))).mean()
        self.actor_opt.zero_grad()
        actor_loss.backward()
        self.actor_opt.step()

        # Alpha: automatically tune how random the actor should be.
        alpha_loss = -(self.log_alpha * (logp.detach() + self.target_entropy)).mean()
        self.alpha_opt.zero_grad()
        alpha_loss.backward()
        self.alpha_opt.step()

        # Slowly move the target critics toward the critics (keeps learning stable).
        with torch.no_grad():
            for p, tp in zip(self.critics.parameters(), self.target_critics.parameters()):
                tp.mul_(1 - self.tau).add_(self.tau * p)
        return critic_loss.item()
