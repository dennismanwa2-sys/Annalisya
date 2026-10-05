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

## Still to measure

- Laser accuracy/noise at known distances (10-150 cm).
- Laser through the clear shell (hamster ball).
