"""A curriculum of worlds behind one environment.

It holds one RobotEnv per stage. Each episode uses the newest unlocked stage,
except for a fraction of episodes that revisit an earlier one so old skills
aren't forgotten. The training script decides when to unlock the next stage.
"""

import gymnasium as gym

from worlds.stages import STAGE_NAMES


class Curriculum(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, make_env, max_stage=4, revisit=0.2):
        """make_env(stage) -> RobotEnv. All stages must share one body."""
        self.envs = {s: make_env(s) for s in range(1, max_stage + 1)}
        self.unlocked = 1
        self.revisit = revisit
        self.active = self.envs[1]
        self.observation_space = self.active.observation_space
        self.action_space = self.active.action_space

    def unlock_next(self) -> bool:
        if self.unlocked == len(self.envs):
            return False
        self.unlocked += 1
        print(f"*** Stage {self.unlocked} unlocked: {STAGE_NAMES[self.unlocked]} ***")
        return True

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        stage = self.unlocked
        if stage > 1 and self.np_random.random() < self.revisit:
            stage = int(self.np_random.integers(1, stage))
        self.active = self.envs[stage]
        return self.active.reset(seed=int(self.np_random.integers(2 ** 31)))

    def step(self, action):
        return self.active.step(action)

    # The active world's parts, for scripts that measure or draw things.
    @property
    def stage(self):
        return next(s for s, env in self.envs.items() if env is self.active)

    @property
    def body(self):
        return self.active.body

    @property
    def model(self):
        return self.active.model

    @property
    def data(self):
        return self.active.data

    @property
    def obs_names(self):
        return self.active.obs_names
