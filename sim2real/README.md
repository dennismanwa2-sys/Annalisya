# sim2real — curiosity-driven robot brain, trained in simulation

A learning project: train a small "brain" in MuJoCo using curiosity, then load it
onto a cheap real robot. The first body is a pendulum-driven rolling ball.

## Layout

```
bodies/base.py            what every robot body must provide
bodies/pendulum_ball.py   the ball: physical parameters, sensors (incl. laser), actuators
worlds/stages.py          curriculum worlds 1-4: floor, walls, objects, ramps & surfaces
envs/curriculum.py        one env holding all stages; unlocks them one by one
envs/realism.py           sensor noise/bias/delay/rounding; actuator delay/deadband/battery sag
envs/robot_env.py         Gymnasium environment = body + world + realism
                          (randomize=True: new physics every episode; slew-rate limit)
envs/memory.py            FrameStack: the brain sees its last few observations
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
scripts/evaluate_robustness.py  Phase 5B: go-to brains tested on extreme balls
scripts/train_curious.py  Phases 4-5A: curiosity through the curriculum
                          (--reward disagreement/none/random/error, --max-stage)
scripts/evaluate_curious.py compare all curriculum runs: exploration, pushing, jerk
scripts/watch_curious.py  watch a curious brain (--stage) with a live "surprise" meter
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

Phase 4 ran on the flat floor only. Since Phase 5A, the same script runs the
whole curriculum; `--max-stage 1` repeats the Phase 4 setup.

Reference (flat floor, 200k steps): curiosity explored 7,885 body-state cells
vs. 6,882 without curiosity.

## Phase 5A — curriculum worlds and the distance sensor

```powershell
python -m scripts.teleop_ball --stage 4             # drive around the new worlds
python -m scripts.train_curious                     # ~1-1.5 h
python -m scripts.train_curious --reward none       # control (optional)
python -m scripts.train_curious --reward random     # baseline (optional, faster)
python -m scripts.evaluate_curious
python -m scripts.watch_curious --stage 3
```

Phase 5A is done when the stages unlock by themselves, exploration jumps as
each new world opens, and the curious brain explores more than both baselines.

Reference (320k steps): curiosity experienced 39,674 body-state cells vs.
20,286 for random actions and 13,602 without curiosity. Known limits: the jerk
penalty (0.05) barely affects the curious brain, and it bumps walls rather
than avoiding them (curiosity doesn't reward avoiding anything).

## Phase 5B — tough brains: domain randomization, memory, smooth motors

```powershell
python -m scripts.train_go_to                          # Brain A: one fixed ball
python -m scripts.train_go_to --randomize --memory 4   # Brain B: tough brain
python -m scripts.evaluate_robustness
python -m scripts.watch_go_to --model runs/go_to_random_mem4/model.zip
```

Brain A and Brain B can train at the same time on two computers; copy
`model.zip`, `config.json` and `progress.csv` from `runs/go_to` back before
evaluating. `--resume` continues an interrupted run up to `--steps` in total.

Reference (300k steps each, 30 targets per ball): both brains reached 100% of
targets on every test ball, including balls beyond the training ranges; the
tough brain was faster everywhere (2.4 s vs 3.0 s average on the extreme balls,
3.0 s vs 3.5 s on "all bad") and smoother (jerk 0.17 vs 0.23).
