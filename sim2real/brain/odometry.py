"""Dead reckoning: where am I, from my own sensors only?

The ball adds up how far it rolled and which way it was facing, like counting
steps with your eyes closed. Everything here is computable on the real robot:

    heading  += turn rate (gyro around "up") * dt   (or the IMU's fused heading)
    distance += (drive encoder + gyro around the axle) * shell radius * dt

Why the gyro is in the distance: the encoder measures the shell's spin
*relative to the pendulum*, and the pendulum rocks back and forth. Adding the
pendulum's own spin around the axle (the IMU's y-axis) gives the shell's real
spin, which is what rolls the ball.

Integrating the gyro alone falls apart in long runs: every bump and pendulum
swing adds a few degrees. The BNO085 fuses its own sensors into a heading that
drifts only ~0.5 deg/min, so pass that as `heading` when you have it.

Errors still add up over time (drift), so the estimate gets worse the farther it
goes. Bumping into walls the map already knows can correct it later (SLAM).
"""

import numpy as np


class DeadReckoning:
    def __init__(self, obs_names, frames, shell_radius, dt=0.02, speed_scale=1.0):
        """speed_scale: calibration factor (roll a known distance on the real floor
        and divide true by estimated)."""
        self.frame = len(obs_names)
        self.frames = frames
        self.gravity = [obs_names.index(f"gravity_{axis}") for axis in "xyz"]
        self.gyro = [obs_names.index(f"gyro_{axis}") for axis in "xyz"]
        self.drive = obs_names.index("drive_speed")
        self.radius, self.dt, self.speed_scale = shell_radius, dt, speed_scale
        self.reset()

    def reset(self, x=0.0, y=0.0, heading=0.0):
        """The map's frame is wherever the ball starts, facing +x."""
        self.x, self.y, self.heading = x, y, heading
        self.travelled = 0.0
        self.speed = 0.0  # latest estimate, m/s (negative = rolling backward)
        self.heading_offset = None  # fused heading at the start

    def update(self, obs, heading=None):
        """Feed one (stacked) observation; returns (x, y, heading).
        heading: the IMU's fused heading (radians, any zero) if available."""
        newest = np.asarray(obs)[(self.frames - 1) * self.frame:]
        up = -newest[self.gravity]
        up /= np.linalg.norm(up) + 1e-9
        gyro = newest[self.gyro] * 5.0          # undo the /5 normalization
        turn_rate = gyro @ up
        spin = newest[self.drive] * 15.0 + gyro[1]  # shell spin around the axle
        speed = spin * self.radius * self.speed_scale
        self.speed = speed
        if heading is None:
            self.heading += turn_rate * self.dt
        else:
            if self.heading_offset is None:
                self.heading_offset = heading - self.heading
            self.heading = heading - self.heading_offset
        self.x += speed * np.cos(self.heading) * self.dt
        self.y += speed * np.sin(self.heading) * self.dt
        self.travelled += abs(speed) * self.dt
        return self.x, self.y, self.heading
