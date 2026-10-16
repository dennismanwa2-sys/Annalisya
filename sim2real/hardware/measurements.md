# Real sensor measurements (Feather ESP32-S3 + BNO085 + VL53L0X, CircuitPython 10.3.1)

Taken with `hardware/code.py`, board on a desk (2026-10-05).

## BNO085 at rest (10 s, 100 Hz)

| channel | real std | sim noise | real bias at rest | sim bias std |
|---|---|---|---|---|
| gravity | 0.0002-0.0006 | 0.01 | (tilt ~5 deg, see below) | 0.02 |
| gyro (rad/s) | 0.0006-0.0008 | 0.02 | ~0.0002 | 0.02 |
| accel (m/s^2) | 0.00-0.02 | 0.1 | - | 0.1 |

- Gyro readings come in steps of ~0.002 rad/s; accel in steps of ~0.04 m/s^2.
- "Flat" read ~5 deg tilted (desk/cable); |gravity| = 0.97 g, |accel| = 9.54 m/s^2
  (~3% low before the BNO085 has self-calibrated).

## Axis conventions vs. the simulation

- **Gravity sign is flipped**: chip up reads gravity_z = +0.97, upside down -0.995.
  The sim's gravity channel is the *down* direction (0, 0, -1 when level), so the
  robot must use `-gravity`.
- Accel matches the sim (+9.5 on z when chip up).
- Gyro z is positive when turning left (counter-clockwise from above), chip up:
  same as the sim.

## Read speed

| sensor | per reading | per second |
|---|---|---|
| BNO085 (gravity + gyro + accel) | 5.2 ms | 192 |
| VL53L0X (default 33 ms budget) | 37.8 ms | 26 |

The laser is slower than the brain's 20 ms step: on the robot use a ~20 ms
timing budget, and in the sim hold the laser reading for 2 steps.

## VL53L0X distance (board ~9 cm above the floor, like in the ball, facing a wall)

| measured (paper lengths) | laser mean | std |
|---|---|---|
| 28 cm | 35.2 cm | 0.3 cm |
| 56 cm | 68.1 cm | 0.8 cm |
| 74 cm | 97.2 cm | 2.8 cm |

- Reads 20-30% long. Could be a sensor scale error or the hand measurement;
  either way the robot needs a distance calibration, and the sim should
  randomize the laser's scale per episode.
- Noise grows with distance (sim assumes a flat 1 cm).
- Held by hand / near the desk, the ~25 deg wide cone hit the desk, floor or
  hand and gave short, jumpy readings. The sim uses a thin ray.
- The protective sticker on the chip must be removed (it read ~4 cm at any distance).

## VL53L0X through the hamster ball's plastic (plastic ~5 cm in front of the chip)

| wall at | laser mean | std |
|---|---|---|
| 36 cm (solid) | 12.1-12.2 cm | 0.2 cm |
| 64 cm (solid) | 11.7 cm | 0.2 cm |
| 96 cm (solid) | 13.1 cm | 0.2 cm |
| 96 cm (through a vent) | 4.5 cm | 0.2 cm |

The laser sees the plastic itself, not the wall: light bouncing straight back
off the shell ("crosstalk"). Looking straight through a sphere's surface (as
from the ball's center) is the worst case for this.

## Still to measure

- Plastic tilted ~20 deg to the laser, and plastic touching the chip.

## Heading (BNO085 game rotation vector), code.py options 8 and 9

- Sitting still on the desk for 5 minutes: drifted **0.05 degrees** in total
  (-0.01 deg/min). The sim allows up to 1 deg/min, so it is pessimistic.
- Turning flat on the desk (board inside a closed notebook, spun by hand),
  the chip's own heading and our gyro-integrated heading agreed within
  **0.3 degrees**: 89.6 vs 89.3 after a quarter turn, -176.5 vs -176.6 after
  a second one. Counter-clockwise seen from above = positive, as in the sim.
- The first try read 7 degrees for a 90-degree turn because the board was
  being flipped over (the "up" axis went +z -> -y -> -z), not turned flat.
  The heading math now measures the turn around the vertical, so it works
  however the board is mounted (it was chip side down in the good run).

## Brain on the Feather (code.py option 10)

Exported with `python -m scripts.export_brain`, run by `hardware/mlp.py`.

| | time per run |
|---|---|
| goal brain (ulab) | 4.07 ms |
| bump sense (ulab) | 4.99 ms |
| goal brain (plain Python) | 72.71 ms |
| bump sense (plain Python) | 91.65 ms |
| reading the BNO085 | 5.73 ms |

Answers match PyTorch (motor commands within 0.000001). One full step (read
+ brain + bump sense) = 14.8 ms of the 20 ms budget: the ball can think on its
own, with ulab. Headroom ~5 ms for the motor driver and servo; if needed, the
bump sense can run every other step.

## Laser through the closed shell, second try (sensor off-center)

Sensor inside the snapped ball, through the door, on a hand-held pencil;
beam beside the seam, away from vents.

- At the ball's center: 0.20-0.29 m with the wall ~39 cm away. Jumpy and
  short: the shell's reflection mixes in (the beam hits the shell head-on).
- 4-5 cm **below** center, pointing level: 0.37-0.41 m with the wall ~39 cm
  away, steady. At ~1 m, some readings of ~1 m (hand-held, hard to keep steady).
- So, unlike the first test (always ~12 cm with the sensor against the shell),
  below center the laser seems to see the wall: the beam meets the curved
  shell at a slant, so the reflection misses the sensor. Not yet proven with a
  fixed mount. Re-test once the frame is printed, with the sensor screwed in.

## Motor driver (code.py option 11, before the motor arrived)

SparkFun Qwiic Motor Driver on the STEMMA QT chain: shows up at 0x5D,
answers with ID 0xA9, reports ready and accepts the enable and drive commands
(robot.py talks to it directly over I2C). No motor, servo or encoder attached
yet, so the speeds read 0.

## WiFi driving test (battery, no motor yet)

- BallRobot network + scripts/remote.py: 935-940 steps per run, 0 packets lost,
  battery gauge 3.93-3.94 V.
- Reading the BNO085: Adafruit library 11.5-12.2 ms per read (3 I2C exchanges
  per message); hardware/bno_fast.py 1.1 ms (2 exchanges), 1-read mode 4.4 ms.
  Gravity from the fast reader: 9.66 m/s^2.
- Slowest step in a 5-step window: 47.7 ms with the library, 21.9 ms with the
  fast reader (typical steps much shorter; the occasional slow one comes from
  WiFi sends / battery reads).
- BNO085 reports set to every 20 ms: every 10 ms (4 reports) flooded I2C and
  froze the loop for seconds.

## Fit-test card (Walter Library Prusa, PLA, Oct 9)

| part | tight / grips | loose / slides through |
|---|---|---|
| 693ZZ bearing (8 mm) | hole 2: 8.1 mm | |
| 3 mm dowel pin | hole 2: 3.1 mm (pressed in) | hole 3: 3.2 mm (turns freely) |
| M3x6 screw | hole 2: 2.8 mm (cuts thread) | hole 3: 3.2 mm |
| M2x8 screw, and the servo's own screws | hole 2: 1.9 mm (cuts thread) | hole 3: 2.2 mm |
| MG90S body (22.8 x 12.2) | +0.4 mm pocket fits | |

The printer makes holes ~0.1 mm small. scripts/make_frame.py uses these sizes.
Feather headers soldered the same day (pins on the chip side), all joints good.

## Servo (Oct 12)

MG90S on pin 9, powered from BAT. First try didn't move: at the servo plug the
signal and ground jumpers were swapped (match the colors: brown-GND,
red-BAT, orange-9). After the fix: swings the same amount both ways, holds
quietly, arm straight at 90 -> `SERVO_CENTER_DEG = 90` (the default). Option 14
first updated it 10x a second, which made it tick like a clock; now 50x (as
the brain does).

Measured for the frame: body 22 x 11 mm (pocket kept at 22.8 x 12.2 + 0.4),
shaft 16 mm from the far end, ear underside to bottom 17 mm, ears 31.5-32 mm
tip to tip, cross horn 36 x 18 mm. Battery 60 x 28 x 17 mm.

## WiFi file updates (Oct 14)

`settings.toml` on CIRCUITPY joins the iPhone hotspot (Maximize Compatibility
on). First tries failed with `ConnectionError: Unknown failure 2`: a typo in the
hotspot password in settings.toml (typing it by hand in the REPL connected).
After fixing it the Feather joins by itself at 172.20.10.3.
`python -m scripts.upload --host 172.20.10.3` sent all 10 files (code, robot,
remote, mlp, bno_fast, brain/) on battery, and the Feather restarted with them.

## Printed parts fit check (Oct 14)

Pendulum v2 (two parts) and the door hub, PLA: both 693ZZ bearings press in
(door hub and the pendulum's rear arm), 6 quarters fit a well, the cross horn
sits in its cross recess without turning but a little loose (fine: its screws
clamp it; a drop of superglue if it still wiggles). Battery measured 61 x 37 x
7 mm (the earlier 60 x 28 x 17 was wrong) -> pendulum v3. A 3 mm post (v1) and
a 1.6 mm cover hook snapped -> v3 uses nothing under 4 mm for load, no hooks.

## Smoother driving brain (simulation, Oct 15)

The old brain (goals_nolaser) buzzes: its motor command changes by 0.24 per
20 ms step and reverses direction 97% of the time. Retrained with a penalty on
command changes (`scripts/train_goals.py --smooth`), tested on the same 80
goals (`scripts/evaluate_smooth.py`):

| brain | on target | jitter | flips |
|---|---|---|---|
| goals_nolaser (old Feather brain) | 83% | 0.244 | 97% |
| goals_smooth1 | 77% | 0.238 | 94% |
| goals_smooth4 | 83% | 0.059 | 67% |

goals_smooth4 hits its targets as often with 4x less jitter. Exported to
`hardware/brain/` as the Feather's brain (its own math matches PyTorch to
0.0000002). The old brain is kept in `hardware/brain_old/`: to go back, copy
it over `hardware/brain/` and upload.

On the Feather (code.py option 10, Oct 15): MATCH (motor commands off by
0.000001); brain 3.5 ms, bump sense 4.6 ms (ulab); full step 15.3 ms of the
20 ms budget -> fits.
