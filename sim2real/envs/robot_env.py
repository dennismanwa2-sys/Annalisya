"""The Gymnasium environment: body + world + realism, behind one standard interface.

    obs, info = env.reset()
    obs, reward, terminated, truncated, info = env.step(action)

obs    = the real robot's sensor numbers (noisy, normalized) + its last command
action = one number in -1..1 per actuator
info["privileged"] = simulation-only truth (position etc.), never part of obs

Physics each episode: the design values, or with randomize=True a random
variation (domain randomization), or a specific one via
env.reset(options={"physics": {...}}) for testing.
"""

import gymnasium as gym
import mujoco
import numpy as np

from bodies.base import Body
from envs.realism import ActuatorModel, SensorModel

OBS_LIMIT = 10.0  # normalized readings are clipped to +/- this
MAX_SENSOR_DELAY, MAX_ACTION_DELAY = 3, 2  # control steps (20 ms each)


def sample_realism(rng, randomize) -> dict:
    """Delays, noise and battery sag. Randomized episodes get wider ranges."""
    if not randomize:
        return {"sensor_delay": int(rng.integers(0, 3)), "action_delay": int(rng.integers(0, 2))}
    return {"sensor_delay": int(rng.integers(0, MAX_SENSOR_DELAY + 1)),
            "action_delay": int(rng.integers(0, MAX_ACTION_DELAY + 1)),
            "noise": rng.uniform(0.5, 2.0), "battery_sag": rng.uniform(0.0, 0.2)}


class RobotEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, body: Body, world, control_dt=0.02, episode_seconds=20.0,
                 randomize=False, max_command_change=0.25):
        self.body = body
        self.world = world
        self.model = world.build(body)
        self.data = mujoco.MjData(self.model)
        self.frame_skip = round(control_dt / self.model.opt.timestep)
        self.max_steps = round(episode_seconds / control_dt)
        self.randomize = randomize
        # Slew-rate limit: how much a motor command may change per step. The real
        # robot's firmware does the same, to protect the gearbox and battery.
        self.max_command_change = max_command_change

        self.actuator_ids = [self.model.actuator(name).id for name in body.actuators]
        self.sensors = SensorModel(body.channels, MAX_SENSOR_DELAY)
        self.actuation = ActuatorModel(body.battery_powered, MAX_ACTION_DELAY)

        n_act = len(body.actuators)
        self.obs_names = ([c.name for c in body.channels]
                          + [f"last_{name}" for name in body.actuators])
        self.action_space = gym.spaces.Box(-1.0, 1.0, (n_act,), np.float32)
        self.observation_space = gym.spaces.Box(
            -OBS_LIMIT, OBS_LIMIT, (len(self.obs_names),), np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)  # sets self.np_random
        rng = self.np_random
        if options and "physics" in options:
            physics = {**sample_realism(rng, False), **options["physics"]}
        elif self.randomize:
            physics = {**self.body.sample_physics(rng), **self.world.sample_physics(rng),
                       **sample_realism(rng, True)}
        else:
            physics = sample_realism(rng, False)
        self.physics = physics
        self.body.apply_physics(self.model, physics)
        self.world.apply_physics(self.model, physics)
        mujoco.mj_setConst(self.model, self.data)

        mujoco.mj_resetData(self.model, self.data)
        self.body.on_reset(self.model, self.data, rng)
        self.world.on_reset(self.model, self.data, rng)
        mujoco.mj_forward(self.model, self.data)

        self.sensors.reset(rng, self.body.read_sensors(self.model, self.data),
                           physics["sensor_delay"], physics.get("noise", 1.0))
        self.actuation.reset(physics["action_delay"], self.body.deadband,
                             physics.get("battery_sag", 0.0))
        self.last_action = np.zeros(len(self.actuator_ids))
        self.steps = 0
        return self._observe(), self._info()

    def step(self, action):
        action = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        if self.max_command_change:
            change = np.clip(action - self.last_action,
                             -self.max_command_change, self.max_command_change)
            action = self.last_action + change
        self.last_action = action
        self.data.ctrl[self.actuator_ids] = self.actuation(action, self.steps / self.max_steps)
        for _ in range(self.frame_skip):
            mujoco.mj_step(self.model, self.data)
        self.steps += 1

        # No reward here: tasks (see tasks/) wrap this env and add their own.
        truncated = self.steps >= self.max_steps
        return self._observe(), 0.0, False, truncated, self._info()

    def _observe(self):
        sensed = self.sensors(self.body.read_sensors(self.model, self.data))
        obs = np.concatenate([sensed, self.last_action])
        return np.clip(obs, -OBS_LIMIT, OBS_LIMIT).astype(np.float32)

    def _info(self):
        return {"privileged": self.body.privileged(self.model, self.data)}


def make_ball_env(stage=1, random_start=False, laser=True, furniture=False,
                  **kwargs) -> RobotEnv:
    """The standard setup: the pendulum ball in a curriculum world (1 = flat floor)."""
    from bodies.pendulum_ball import PendulumBall
    from worlds.stages import StageWorld
    control_dt = kwargs.get("control_dt", 0.02)
    return RobotEnv(PendulumBall(control_dt=control_dt, laser=laser),
                    StageWorld(stage, random_start=random_start, furniture=furniture),
                    **kwargs)
