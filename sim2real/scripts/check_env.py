"""Phase 2 checks for the ball environment (no window needed).

Run from the sim2real folder:
    python -m scripts.check_env
"""

import time

import mujoco
import numpy as np
from gymnasium.utils.env_checker import check_env

from envs.robot_env import make_ball_env


def drive_for(env, seconds, action):
    for _ in range(round(seconds / 0.02)):
        obs, *_ = env.step(action)
    return obs


def main():
    env = make_ball_env()
    print(f"Observation: {env.observation_space.shape[0]} numbers: {', '.join(env.obs_names)}")
    print(f"Action:      {env.action_space.shape[0]} numbers: {', '.join(env.body.actuators)}\n")

    # 1. Gymnasium's official checker (raises an error if anything is off).
    check_env(env, skip_render_check=True)
    print("1. Gymnasium check_env: passed")

    # 2. Sitting still, the IMU should feel gravity straight down: about (0, 0, -1).
    obs, _ = env.reset(seed=1)
    obs = drive_for(env, 1.0, [0.0, 0.0])
    gx, gy, gz = obs[0:3]
    print(f"2. Gravity seen at rest:   ({gx:+.2f}, {gy:+.2f}, {gz:+.2f})  (expect ~ 0, 0, -1)")

    # 3. Motor deadband: a tiny command does nothing, a real one moves the ball.
    for command in (0.08, 0.3):
        _, info = env.reset(seed=2)
        start = info["privileged"]["position"][:2]
        drive_for(env, 2.0, [command, 0.0])
        moved = np.linalg.norm(env.unwrapped._info()["privileged"]["position"][:2] - start)
        print(f"3. Drive {command:.2f} for 2 s:     moved {moved:.2f} m")

    # 4. No cheating: shifting the ball 3 m must not change what the brain sees.
    #    (If position leaked into the observation, these would differ.)
    actions = np.random.default_rng(0).uniform(-1, 1, (100, 2))
    runs = []
    for shift in (0.0, 3.0):
        env.reset(seed=3)
        env.data.qpos[0] += shift
        mujoco.mj_forward(env.model, env.data)
        runs.append(np.array([env.step(a)[0] for a in actions]))
    same = np.allclose(runs[0], runs[1], atol=1e-4)
    print(f"4. Position leak test:     {'passed' if same else 'FAILED'}")

    # 5. Speed of a random "brain".
    env.reset(seed=4)
    n, t = 3000, time.perf_counter()
    for _ in range(n):
        *_, truncated, _ = env.step(env.action_space.sample())
        if truncated:
            env.reset()
    rate = n / (time.perf_counter() - t)
    print(f"5. Random agent:           {rate:,.0f} steps/s "
          f"= {rate * 0.02 / 60:,.1f} minutes of robot life per second")


if __name__ == "__main__":
    main()
