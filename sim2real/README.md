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
scripts/train_goals.py    Phase 6: goals stated in the robot's own senses (+ curiosity)
scripts/evaluate_goals.py goal brains vs. random, incl. goals never practiced
scripts/watch_goals.py    give a goal brain orders with the keyboard
tasks/sensor_goals.py     speed / turn / distance-ahead / tilt goals and their rewards
brain/her.py              replay memory with hindsight (misses become lessons)
brain/bump.py             learned bump sense: "am I pressed against something?"
scripts/train_bump.py     train + test the bump sense (~5 min)
brain/odometry.py         dead reckoning: position from encoder + gyro only
scripts/test_odometry.py  how far dead reckoning drifts (outputs/odometry.png)
hardware/code.py          CircuitPython sensor bring-up + experiments (Feather ESP32-S3)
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

## Phase 6 — goals in the robot's own senses

```powershell
python -m scripts.train_goals                     # Brain G: goals only (~1.5-2 h)
python -m scripts.train_goals --curiosity 0.2     # Brain GC: goals + curiosity
python -m scripts.evaluate_goals
python -m scripts.watch_goals                     # arrows / A / S / Enter
```

Goals use only what the real ball measures: drive speed (encoder), turn rate
(gyro around "up"), distance ahead (laser) and tilt (IMU). Approach goals
("stop X cm from what's in front") are only given when something is in front,
and require being stopped and level: the laser rides on the pendulum, so a
tilted laser sees the floor. That's also why the laser now sits at axle height.

Reference (400k steps each, 20 goals per type, time on target):

| goal | G | GC (curiosity 0.2) | random |
|---|---|---|---|
| speed | 92% | 85% | 10% |
| turn | 84% | 93% | 20% |
| speed + turn | 50% | 51% | 3% |
| approach | 13% | 0% | 0% |
| still | 100% | 99% | 12% |
| never-practiced goals (avg of 4) | 46% | 36% | 2% |

Known limit: approach is still unreliable. Curiosity helped turning but not
approach, and didn't beat goals-only overall.

### Phase 6 follow-up: real sensor numbers

The sensor model now uses the real BNO085/VL53L0X measurements
(`hardware/measurements.md`): laser every other step, jitter growing with
distance, a random ±25% laser calibration error, calmer IMU, ±6° IMU tilt.

In this harsher sim, the original Brain G kept its core skills (speed 95%,
turn 85%, still 99%) but approach fell to 5%. A brain retrained in it did no
better (speed 89%, turn 85%, still 100%, approach 0%, new goals 27% vs 44%),
so the original stays the reference. Plan for the real ball: the learned brain
for speed/turn/still, and a simple hand-written reflex for approach.

## Without the laser: feeling for walls

The real VL53L0X can't see through the hamster-ball shell (it reads the shell
itself), so the ball runs without it (`--no-laser`) and finds walls by touch.
Raw accelerometer jolts can't tell a gentle wall touch from the pendulum's own
swinging, so a small network learns "touching something" from the simulation:

```powershell
python -m scripts.train_bump
python -m scripts.train_goals --no-laser --name goals_nolaser
```

Reference (40 unseen episodes): at threshold 0.5 it's right 86% of the time it
says "bump", catches 78% of all contacts and 96% of solid ones (0.2 s+), with
~3 false alarms per minute.

No-laser Brain G (`runs/goals_nolaser`, 400k steps, real-sensor sim) — the
brain for the real ball:

| goal | no-laser G | original G (with laser) | random |
|---|---|---|---|
| speed | 93% | 95% | 10% |
| turn | 88% | 85% | 20% |
| speed + turn | 33% | 48% | 3% |
| still | 99% | 99% | 10% |
| never-practiced (speed ±10, turn 1.4) | 59% | 58% | 3% |

## Mapping, step 2 — dead reckoning

```powershell
python -m scripts.test_odometry
```

Speed = (drive encoder + gyro around the axle) × shell radius (the encoder alone
misses the pendulum's rocking); heading = gyro turn rate, integrated.

Reference (12 drives of 24 s, ~4.3 m each, real-sensor sim, no-laser Brain G
following random goals): position error at the end 0.22 m = 5% of the distance;
heading error 14°; the distance itself reads 8% short (`--scale 1.09` fixes
that, but the heading error dominates). The simulated gyro bias (0.005 rad/s)
is ~25x the real BNO085's, so the real heading may drift less.

## Mapping, step 3 — a map by touch

```powershell
python -m scripts.map_room            # furnished 4 x 4 m room (bed, desk, dresser, divider)
python -m scripts.map_room --empty    # just the walls
```

1. **Explore** (3 min): roll straight; when the bump sense fires, mark a wall
   square just past the shell, back up, turn a random amount, go on. Every
   square rolled through is marked as open floor (5 cm squares).
2. **Errands**: from the same start, visit 6 random spots twice — without the
   map (straight at each spot, forgetting every bump) and with it (A* paths that
   keep 15 cm from known walls, adding new bumps as it goes).

Heading comes from the IMU's own fused heading (the BNO085's "game rotation
vector", simulated with a random drift up to 1°/min), not from adding up the
gyro: over 3 minutes of bumping, the gyro-only estimate ended meters off;
with the fused heading it ends 0.2–0.5 m off.

Reference (furnished room, seeds 0–3, 3 min of exploring each):

| | reached | real hits |
|---|---|---|
| without map | 15 / 24 | 152 |
| with map | 19 / 24 | 39 |

The bump sense felt about as many bumps as really happened (25–35 per run);
40–79% of the map's wall squares are within 15 cm of a real surface (the rest
are false alarms or drift). In the empty room, straight lines never hit
anything, so the map doesn't matter there. Saves `outputs/bump_map.png`.

## Phase 7 tools: is the simulation right about the real ball?

```powershell
python -m scripts.remote                                  # drive over WiFi; saves real_logs/<time>.csv
python -m scripts.referee VIDEO.MOV --measure             # track the ball in an overhead phone video
python -m scripts.compare real_logs/DRIVE.csv --fit --track real_logs/VIDEO_track.csv
```

`compare` feeds the real drive's motor/steer commands into the simulated ball
and plots both (rolling speed, turning, pendulum lean). `--fit` tries 75
settings of motor strength, motor top speed and dead band and reports the best
match; `--track` lines up the referee's video measurements by time.
Self-tests: `python -m scripts.test_referee` (fake video with a known path:
~1.3 cm, ~0.02 m/s, ~0.04 rad/s off) and `python -m scripts.test_compare` (fake
drive with secret physics 0.8 / 0.8 / 0.2: found exactly; fake 2.3 s clock
offset: found 2.26 s).
