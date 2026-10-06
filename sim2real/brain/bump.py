"""A learned bump sense: "am I pressed against something right now?"

Without a distance sensor (the real shell blocks the laser), the ball finds
walls by touching them. Raw accelerometer jolts don't work for this: the
swinging pendulum jolts harder during normal driving than a gentle wall touch
does. The telling pattern is subtler: pushing without rolling, the pendulum
climbing, the shell's spin changing. So a small network learns it from the
simulation, which knows exactly when the shell is touching a wall or object.

Its input is the same kind of short sensor history the brain sees, so it can
run on the robot next to the brain (it's even smaller).
"""

import torch
import torch.nn as nn

HISTORY = 8  # control steps of sensor history (0.16 s)


class BumpDetector(nn.Module):
    def __init__(self, obs_dim, hidden=64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(obs_dim, hidden), nn.ReLU(),
                                 nn.Linear(hidden, hidden), nn.ReLU(),
                                 nn.Linear(hidden, 1))

    def forward(self, obs):
        """Logit of "touching something"; sigmoid gives the probability."""
        return self.net(obs).squeeze(-1)

    @torch.no_grad()
    def probability(self, obs):
        return torch.sigmoid(self(torch.as_tensor(obs, dtype=torch.float32))).numpy()


def touching(env) -> bool:
    """Simulation-only truth: is the shell touching anything besides the floor?"""
    robot = env.unwrapped
    model, data = robot.model, robot.data
    shell, floor = model.geom("shell").id, model.geom("floor").id
    for c in data.contact[:data.ncon]:
        if shell in (c.geom1, c.geom2) and floor not in (c.geom1, c.geom2):
            return True
    return False
