"""The Gymnasium environment: body + world + realism, behind one standard interface.

    obs, info = env.reset()
    obs, reward, terminated, truncated, info = env.step(action)

obs    = the real robot's sensor numbers (noisy, normalized) + its last command
action = one number in -1..1 per actuator
info["privileged"] = simulation-only truth (position etc.), never part of obs
"""

import gymnasium as gym
import mujoco
import numpy as np

from bodies.base import Body
from envs.realism import ActuatorModel, SensorModel

OBS_LIMIT = 10.0  # normalized readings are clipped to +/- this


class RobotEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, body: Body, world, control_dt=0.02, episode_seconds=20.0,
                 reward_fn=None, max_sensor_delay=2, max_action_delay=1):
        self.body = body
        self.model = world.build(body)
        self.data = mujoco.MjData(self.model)
        self.frame_skip = round(control_dt / self.model.opt.timestep)
        self.max_steps = round(episode_seconds / control_dt)
        # reward_fn(obs, action, info) -> float. None = no reward (0) yet.
        self.reward_fn = reward_fn

        self.actuator_ids = [self.model.actuator(name).id for name in body.actuators]
        self.sensors = SensorModel(body.channels, max_sensor_delay)
        self.actuation = ActuatorModel(body.deadband, max_action_delay)

        n_act = len(body.actuators)
        self.obs_names = ([c.name for c in body.channels]
                          + [f"last_{name}" for name in body.actuators])
        self.action_space = gym.spaces.Box(-1.0, 1.0, (n_act,), np.float32)
        self.observation_space = gym.spaces.Box(
            -OBS_LIMIT, OBS_LIMIT, (len(self.obs_names),), np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)  # sets self.np_random
        mujoco.mj_resetData(self.model, self.data)
        self.body.on_reset(self.model, self.data, self.np_random)
        mujoco.mj_forward(self.model, self.data)

        self.sensors.reset(self.np_random, self.body.read_sensors(self.model, self.data))
        self.actuation.reset(self.np_random)
        self.last_action = np.zeros(len(self.actuator_ids))
        self.steps = 0
        return self._observe(), self._info()

    def step(self, action):
        action = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        self.last_action = action
        self.data.ctrl[self.actuator_ids] = self.actuation(action)
        for _ in range(self.frame_skip):
            mujoco.mj_step(self.model, self.data)
        self.steps += 1

        obs, info = self._observe(), self._info()
        reward = float(self.reward_fn(obs, action, info)) if self.reward_fn else 0.0
        truncated = self.steps >= self.max_steps
        return obs, reward, False, truncated, info

    def _observe(self):
        sensed = self.sensors(self.body.read_sensors(self.model, self.data))
        obs = np.concatenate([sensed, self.last_action])
        return np.clip(obs, -OBS_LIMIT, OBS_LIMIT).astype(np.float32)

    def _info(self):
        return {"privileged": self.body.privileged(self.model, self.data)}


def make_ball_env(**kwargs) -> RobotEnv:
    """The standard setup: pendulum ball on the flat floor."""
    from bodies.pendulum_ball import PendulumBall
    from worlds.flat import FlatWorld
    control_dt = kwargs.get("control_dt", 0.02)
    return RobotEnv(PendulumBall(control_dt=control_dt), FlatWorld(), **kwargs)
