# sim2real — curiosity-driven robot brain, trained in simulation

A learning project: train a small "brain" in MuJoCo using curiosity, then load it
onto a cheap real robot. The first body is a pendulum-driven rolling ball.

## Layout

```
bodies/base.py            what every robot body must provide
bodies/pendulum_ball.py   the ball: physical parameters, sensors, actuators
worlds/flat.py            curriculum stage 1: flat floor (+ physics timestep, friction)
envs/realism.py           sensor noise/bias/delay/rounding, actuator delay/deadband
envs/robot_env.py         Gymnasium environment = body + world + realism
tasks/go_to.py            task wrapper: roll to a random target (reward + goal inputs)
brain/sac.py              our own SAC (rewards computed fresh at sample time)
brain/world_model.py      ensemble world model; curiosity = members' disagreement
scripts/check_ball.py     Phase 1 physics checks (no window)
scripts/check_env.py      Phase 2 environment checks (no window)
scripts/plot_sensors.py   perfect vs. noisy sensor plot -> outputs/sensors.png
scripts/teleop_ball.py    drive the ball with the keyboard, through the environment
scripts/train_go_to.py    Phase 3: train the go-to-target brain with SAC
scripts/evaluate_go_to.py success rate vs. a random brain + path plot
scripts/watch_go_to.py    watch the trained brain in the viewer
scripts/train_curious.py  Phase 4: curiosity-only training (--reward disagreement/error/none)
scripts/evaluate_curious.py compare exploration of all curious runs vs. random
scripts/watch_curious.py  watch the curious brain with a live "surprise" meter
```

## Phase 1 — setup (Windows)

```powershell
cd sim2real
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

python -m scripts.check_ball    # prints 5 checks + simulator speed
python -m scripts.teleop_ball   # opens the viewer
```

Teleop keys (click the viewer first): arrows = drive/steer, Enter = stop,
Backspace = reset.

Phase 1 is done when the ball rolls, turns both ways, and you can see the
pendulum swing when you stop suddenly.

## Phase 2 — the environment

```powershell
pip install -r requirements.txt   # adds gymnasium + matplotlib
python -m scripts.check_env
python -m scripts.plot_sensors
python -m scripts.teleop_ball
```

Phase 2 is done when check_env passes, the sensor plot makes sense, and
teleop shows the 12 numbers the brain receives.

## Phase 3 — first training: go to a target

```powershell
pip install -r requirements.txt   # adds stable-baselines3 (and PyTorch, CPU)
python -m scripts.train_go_to     # ~15-30 min; watch success_rate climb
python -m scripts.evaluate_go_to
python -m scripts.watch_go_to
```

Phase 3 is done when the trained brain reaches most targets (reference run:
100% vs. ~2% for a random brain).

## Phase 4 — curiosity

```powershell
python -m scripts.train_curious                  # ~40-60 min
python -m scripts.train_curious --reward none    # control experiment (optional)
python -m scripts.evaluate_curious
python -m scripts.watch_curious
```

Phase 4 is done when the curious brain explores clearly more body states than
the random and no-curiosity brains (reference: 4,351 vs. 3,326 and 1,701).
