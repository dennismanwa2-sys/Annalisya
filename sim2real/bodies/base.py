"""What every robot body must provide.

The environment and the brain only ever talk to a body through this interface,
so a new body (legged robot, drone) is a new subclass and nothing else changes.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass

import mujoco
import numpy as np


@dataclass(frozen=True)
class Channel:
    """One number a real sensor produces, and how imperfect the real sensor is."""
    name: str
    scale: float             # typical size of the value; used to normalize to about -1..1
    noise: float = 0.0       # std of random jitter on every reading
    bias: float = 0.0        # std of a constant offset, drawn once per episode
    resolution: float = 0.0  # readings are rounded to this step (0 = smooth)
    noise_growth: float = 0.0  # extra jitter std per (value^2), for noise that grows
                               # with distance like a laser's
    every: int = 1           # a new reading every this many control steps (held between)
    out_of_range: float = float("inf")  # true values at/above this read exactly this
                                        # (a laser seeing nothing reports "nothing", no jitter)


class Body(ABC):
    # Actuator names in the model, in the order of the action vector.
    actuators: tuple
    # Commands smaller than this (in -1..1 units) don't move the real actuator.
    deadband: tuple
    # The sensor numbers the real robot can measure, in the order read_sensors returns.
    channels: tuple
    # Which actuators are driven by battery voltage (they weaken as it drains).
    battery_powered: tuple

    @abstractmethod
    def xml(self) -> dict:
        """MuJoCo XML snippets: {"worldbody": ..., "actuator": ..., "sensor": ...}."""

    @abstractmethod
    def read_sensors(self, model: mujoco.MjModel, data: mujoco.MjData) -> np.ndarray:
        """Perfect (noise-free) values for every channel, in physical units."""

    @abstractmethod
    def privileged(self, model: mujoco.MjModel, data: mujoco.MjData) -> dict:
        """Simulation-only ground truth. Never given to the policy."""

    def on_reset(self, model: mujoco.MjModel, data: mujoco.MjData,
                 rng: np.random.Generator) -> None:
        """Set a (possibly random) starting state. Default: the model's initial pose."""

    def sample_physics(self, rng: np.random.Generator) -> dict:
        """Random physical variations for domain randomization. Default: none."""
        return {}

    def apply_physics(self, model: mujoco.MjModel, physics: dict) -> None:
        """Set the model's physics from `physics`; missing keys mean the design value."""
