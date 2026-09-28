"""The world model: an ensemble of small networks that each predict what the
sensors will read next, given what they read now and the action taken.

Curiosity comes from where the ensemble members DISAGREE:
  - never-tried situations: each member guesses differently -> high disagreement
  - familiar situations: they've all learned the answer -> low disagreement
  - pure noise (the "noisy TV"): they all learn to predict the average -> low
    disagreement too, even though their predictions are never exactly right

That last point is why we use disagreement instead of plain prediction error.
"""

import torch
import torch.nn as nn


class EnsembleLinear(nn.Module):
    """K independent linear layers, computed together in one batched operation."""

    def __init__(self, k, n_in, n_out):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(k, n_in, n_out) * (2 / n_in) ** 0.5)
        self.bias = nn.Parameter(torch.zeros(k, 1, n_out))

    def forward(self, x):  # x: (k, batch, n_in)
        return torch.baddbmm(self.bias, x, self.weight)


class WorldModelEnsemble(nn.Module):
    def __init__(self, obs_dim, act_dim, pred_dim, members=5, hidden=128, lr=1e-3):
        super().__init__()
        self.members = members
        self.pred_dim = pred_dim
        self.net = nn.Sequential(
            EnsembleLinear(members, obs_dim + act_dim, hidden), nn.SiLU(),
            EnsembleLinear(members, hidden, hidden), nn.SiLU(),
            EnsembleLinear(members, hidden, pred_dim),
        )
        self.optimizer = torch.optim.Adam(self.parameters(), lr=lr)

    def predict(self, obs, act):
        """Every member's guess of the next sensor readings: (members, batch, pred_dim)."""
        x = torch.cat([obs, act], dim=-1)
        if x.dim() == 2:  # same input for every member
            x = x.unsqueeze(0).expand(self.members, -1, -1)
        return self.net(x)

    def train_step(self, obs, act, next_sensors):
        """One gradient step. Inputs have shape (members, batch, ...): each member
        trains on its own random batch, which keeps the members different."""
        loss = ((self.predict(obs, act) - next_sensors) ** 2).mean()
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        return loss.item()

    @torch.no_grad()
    def disagreement(self, obs, act):
        """Curiosity signal: how much the members disagree (variance across members)."""
        return self.predict(obs, act).var(dim=0).mean(dim=-1)

    @torch.no_grad()
    def prediction_error(self, obs, act, next_sensors):
        """The naive curiosity signal (for comparison): how wrong the average guess is."""
        return ((self.predict(obs, act).mean(dim=0) - next_sensors) ** 2).mean(dim=-1)
