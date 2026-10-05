"""Make perfect simulated signals as imperfect as real hardware.

SensorModel:   perfect readings  -> delayed, biased, noisy, rounded, normalized
ActuatorModel: brain's commands  -> delayed, weakened by battery sag, with small
                                    commands ignored (deadband)

Each episode draws a new delay and new sensor biases, so the brain can't
memorize one particular robot's quirks.
"""

from collections import deque

import numpy as np


class SensorModel:
    def __init__(self, channels, max_delay_steps=3):
        self.scale = np.array([c.scale for c in channels])
        self.noise = np.array([c.noise for c in channels])
        self.bias_std = np.array([c.bias for c in channels])
        self.resolution = np.array([c.resolution for c in channels])
        self.noise_growth = np.array([c.noise_growth for c in channels])
        self.every = np.array([c.every for c in channels])
        self.out_of_range = np.array([c.out_of_range for c in channels])
        self.buffer = deque(maxlen=max_delay_steps + 1)

    def reset(self, rng: np.random.Generator, first_reading: np.ndarray,
              delay: int, noise_scale: float = 1.0):
        self.rng = rng
        self.noise_scale = noise_scale
        self.bias = rng.normal(0.0, self.bias_std) * noise_scale
        self.delay = delay
        self.buffer.clear()
        self.buffer.extend([first_reading] * self.buffer.maxlen)
        # Slow sensors update every few steps; which step is random per episode.
        self.step = int(rng.integers(0, self.every.max()))
        self.held = None

    def __call__(self, clean: np.ndarray) -> np.ndarray:
        self.buffer.append(clean)
        true = self.buffer[-1 - self.delay]
        noise = self.noise + self.noise_growth * true ** 2
        reading = true + self.bias + self.rng.normal(0.0, 1.0, true.shape) * noise * self.noise_scale
        rounded = self.resolution > 0
        reading[rounded] = (np.round(reading[rounded] / self.resolution[rounded])
                            * self.resolution[rounded])
        far = true >= self.out_of_range
        reading[far] = self.out_of_range[far]
        # Channels with no new reading this step repeat their last one.
        if self.held is not None:
            stale = self.step % self.every != 0
            reading[stale] = self.held[stale]
        self.held = reading.copy()
        self.step += 1
        return reading / self.scale


class ActuatorModel:
    def __init__(self, battery_powered, max_delay_steps=2):
        # Which commands are motor voltages (weaken as the battery drains).
        self.battery_powered = np.array(battery_powered)
        self.buffer = deque(maxlen=max_delay_steps + 1)

    def reset(self, delay: int, deadband, battery_sag: float = 0.0):
        self.delay = delay
        self.deadband = np.array(deadband)
        self.battery_sag = battery_sag  # fraction of motor strength lost by episode end
        self.buffer.clear()
        self.buffer.extend([np.zeros_like(self.deadband)] * self.buffer.maxlen)

    def __call__(self, command: np.ndarray, progress: float) -> np.ndarray:
        """progress = how far through the episode we are (0..1)."""
        self.buffer.append(command)
        applied = self.buffer[-1 - self.delay].copy()
        applied[np.abs(applied) < self.deadband] = 0.0
        applied[self.battery_powered] *= 1.0 - self.battery_sag * progress
        return applied
