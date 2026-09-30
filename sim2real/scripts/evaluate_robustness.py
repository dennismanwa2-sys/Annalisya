"""Phase 5B: do the brains still reach targets when the ball isn't the one they expect?

Run from the sim2real folder (after training):
    python -m scripts.evaluate_robustness
    python -m scripts.evaluate_robustness --brains runs/go_to runs/go_to_random_mem4

Each brain is tested on the same targets with "extreme" balls: first at the edges
of the randomization ranges, then beyond them. Each cell shows the share of
targets reached and the average time it took.
"""

import argparse
from pathlib import Path

import numpy as np
from stable_baselines3 import SAC

from tasks.go_to import env_for_brain

BAD = {"motor_strength": 0.7, "motor_speed": 0.8, "shell_mass": 1.2, "pendulum_mass": 1.2,
       "floor_grip": 0.4, "sensor_delay": 3, "action_delay": 2, "battery_sag": 0.2,
       "noise": 2.0, "deadband": 0.2, "servo_stiffness": 0.7, "imu_tilt_deg": (3.0, -3.0)}
CONDITIONS = {
    "normal ball": {},
    "weak motor": {"motor_strength": 0.7, "motor_speed": 0.8},
    "heavy (+20%)": {"shell_mass": 1.2, "pendulum_mass": 1.2},
    "slippery floor": {"floor_grip": 0.4},
    "laggy (100 ms)": {"sensor_delay": 3, "action_delay": 2},
    "draining battery": {"battery_sag": 0.2},
    "noisy sensors": {"noise": 2.0},
    "everything at once": BAD,
    "beyond: weaker motor": {"motor_strength": 0.45, "motor_speed": 0.7},
    "beyond: heavier": {"shell_mass": 1.5, "pendulum_mass": 1.5},
    "beyond: ice": {"floor_grip": 0.2},
    "beyond: all bad": {**BAD, "motor_strength": 0.5, "shell_mass": 1.4,
                        "pendulum_mass": 1.4, "floor_grip": 0.25, "deadband": 0.3},
}


def test(model, env, physics, episodes):
    successes, times, jerks = 0, [], []
    for i in range(episodes):
        obs, _ = env.reset(seed=5000 + i, options={"physics": physics})
        done, last = False, np.zeros(2)
        while not done:
            obs, _, terminated, truncated, info = env.step(model.predict(obs, deterministic=True)[0])
            applied = env.unwrapped.last_action
            jerks.append(np.abs(applied - last).sum())
            last = applied.copy()
            done = terminated or truncated
        if info["is_success"]:
            successes += 1
            times.append(env.unwrapped.steps * 0.02)
    return successes / episodes, np.mean(times) if times else float("nan"), np.mean(jerks)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--brains", nargs="+",
                        default=[str(p) for p in sorted(Path("runs").glob("go_to*"))
                                 if (p / "model.zip").exists()])
    parser.add_argument("--episodes", type=int, default=30)
    args = parser.parse_args()

    names = [Path(b).name for b in args.brains]
    print(f"Targets reached / average time ({args.episodes} tries each):\n")
    print(f"{'':22}" + "".join(f"{n:>22}" for n in names))
    results = {n: [] for n in names}
    times = {n: [] for n in names}
    brains = []
    for b in args.brains:
        model = SAC.load(Path(b) / "model.zip", device="cpu")
        brains.append((model, env_for_brain(Path(b) / "model.zip")))
    jerk = {n: [] for n in names}
    for condition, physics in CONDITIONS.items():
        row = f"{condition:22}"
        for name, (model, env) in zip(names, brains):
            rate, t, j = test(model, env, physics, args.episodes)
            results[name].append(rate)
            times[name].append(t)
            jerk[name].append(j)
            row += f"{rate:>14.0%} {t:5.1f} s"
        print(row)

    print(f"\n{'average, extremes':22}" + "".join(
        f"{np.mean(results[n][1:]):>14.0%} {np.nanmean(times[n][1:]):5.1f} s" for n in names))
    print(f"{'motor jerk':22}" + "".join(f"{np.mean(jerk[n]):>22.2f}" for n in names))
    print(f"{'brain size':22}" + "".join(
        f"{sum(p.numel() for p in m.policy.actor.parameters()) * 4 / 1024:>19.0f} KB"
        for m, _ in brains))


if __name__ == "__main__":
    main()
