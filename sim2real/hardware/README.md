# Hardware bring-up (CircuitPython)

`code.py` runs on the Adafruit Feather ESP32-S3 (CircuitPython 9+). Copy it to
the CIRCUITPY drive and use its menu in Thonny's Shell:
I2C scan, live view, and the four sensor experiments (sit still, tilt,
distance, through plastic) plus a read-speed test.

Libraries (from the sim2real venv on the laptop, Feather plugged in):

```powershell
pip install circup
circup install adafruit_bno08x adafruit_vl53l0x
```

Wiring: Feather STEMMA QT port -> BNO085 -> VL53L0X (daisy-chained QT cables).

## Files for the Feather (copy onto CIRCUITPY)

| file | what |
|---|---|
| `code.py` | the test menu (options 1-12) |
| `mlp.py` | runs the trained networks with ulab |
| `brain/` | the trained brain and bump sense (`python -m scripts.export_brain`) |
| `robot.py` | the real ball: sensors -> brain -> motor and servo. Pins and direction settings at the top |

Option 11 checks the motor driver, servo and encoder (and tells you which
`*_SIGN` setting to flip); option 12 lets the brain drive while you type goals.
`python -m scripts.test_robot_code` runs `robot.py` on the simulated ball, to
check it behaves exactly like the brain did in training.

Wiring (needs the Feather's headers soldered): encoder A -> D5, B -> D6,
encoder power 3V and GND; servo signal -> D9; motor driver on the STEMMA QT
chain, motor wires on its A terminals.
