"""Make perfect simulated signals as imperfect as real hardware.

SensorModel:   perfect readings  -> delayed, biased, noisy, rounded, normalized
ActuatorModel: brain's commands  -> delayed, with small commands ignored (deadband)

Each episode draws a new delay and new sensor biases, so the brain can't
memorize one particular robot's quirks.
"""

from collections import deque

import numpy as np


class SensorModel:
    def __init__(self, channels, max_delay_steps=2):
        self.scale = np.array([c.scale for c in channels])
        self.noise = np.array([c.noise for c in channels])
        self.bias_std = np.array([c.bias for c in channels])
        self.resolution = np.array([c.resolution for c in channels])
        self.max_delay = max_delay_steps
        self.buffer = deque(maxlen=max_delay_steps + 1)

    def reset(self, rng: np.random.Generator, first_reading: np.ndarray):
        self.rng = rng
        self.bias = rng.normal(0.0, self.bias_std)
        self.delay = int(rng.integers(0, self.max_delay + 1))
        self.buffer.clear()
        self.buffer.extend([first_reading] * self.buffer.maxlen)

    def __call__(self, clean: np.ndarray) -> np.ndarray:
        self.buffer.append(clean)
        reading = self.buffer[-1 - self.delay] + self.bias
        reading = reading + self.rng.normal(0.0, 1.0, reading.shape) * self.noise
        rounded = self.resolution > 0
        reading[rounded] = (np.round(reading[rounded] / self.resolution[rounded])
                            * self.resolution[rounded])
        return reading / self.scale


class ActuatorModel:
    def __init__(self, deadband, max_delay_steps=1):
        self.deadband = np.array(deadband)
        self.max_delay = max_delay_steps
        self.buffer = deque(maxlen=max_delay_steps + 1)

    def reset(self, rng: np.random.Generator):
        self.delay = int(rng.integers(0, self.max_delay + 1))
        self.buffer.clear()
        self.buffer.extend([np.zeros_like(self.deadband)] * self.buffer.maxlen)

    def __call__(self, command: np.ndarray) -> np.ndarray:
        self.buffer.append(command)
        applied = self.buffer[-1 - self.delay].copy()
        applied[np.abs(applied) < self.deadband] = 0.0
        return applied
