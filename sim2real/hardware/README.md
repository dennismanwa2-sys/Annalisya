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
| `code.py` | the test menu (options 1-15) |
| `mlp.py` | runs the trained networks with ulab |
| `brain/` | the trained brain and bump sense (`python -m scripts.export_brain`) |
| `robot.py` | the real ball: sensors -> brain -> motor and servo. Pins and direction settings at the top |
| `remote.py` | driving over WiFi (option 13; starts by itself on battery) |
| `bno_fast.py` | fast motion-sensor reading (used by 7 and 10-13) |
| `settings.toml` | (optional) your hotspot, for WiFi file updates: see below |

Option 11 checks the motor driver, servo and encoder (and tells you which
`*_SIGN` setting to flip); option 12 lets the brain drive while you type goals.
`python -m scripts.test_robot_code` runs `robot.py` on the simulated ball, to
check it behaves exactly like the brain did in training.

Wiring (needs the Feather's headers soldered): encoder A -> D5, B -> D6,
encoder power 3V and GND; servo signal -> D9; motor driver on the STEMMA QT
chain, motor wires on its A terminals.

## Hand scan: map a room with the laser (no motor needed)

The Feather on battery, laptop on the same WiFi (BallRobot, or your hotspot).
Put the Feather + laser on the notebook on the floor in the middle of the room
(the laser at about the height it will have in the ball, pointing out over the
edge), then from the sim2real folder:

    python -m scripts.hand_scan --host 172.20.10.3            (hotspot address)
    python -m scripts.hand_scan --host 172.20.10.3 --mode long

and turn the notebook slowly in place, one full circle in 30-60 s. A live
picture shows what the laser sees; real_logs/scan_<time>.png/.csv are saved.
"long" mode measures slower and more sensitively (does it reach farther?).
`python -m scripts.test_hand_scan` tests the whole chain on the laptop.

## Updating the code over WiFi (no cable)

Once the Feather is inside the ball, update its files over WiFi instead:

1. Once, with USB: copy `settings.toml.example` to CIRCUITPY as `settings.toml`
   and fill in your phone's hotspot name and password and a made-up
   `CIRCUITPY_WEB_API_PASSWORD`. (iPhone: Personal Hotspot -> turn on
   "Maximize Compatibility".) Press RST: Thonny prints the Feather's address.
2. Any time after: hotspot on, Feather on battery (USB unplugged: USB locks
   the files), laptop on the same hotspot. From the sim2real folder:
   `python -m scripts.upload --password <your web password>`
   (add `--host <address>` if `circuitpython.local` isn't found).
   It sends all the Feather files and the brain; the Feather restarts.

The Feather still makes its own BallRobot network for driving at the same time.

## Driving over WiFi (no cable)

On battery the Feather skips the menu and makes a WiFi network **BallRobot**
(password **rollball**). Connect the laptop to it, then from the sim2real folder:

    python -m scripts.remote

Keys: w/s faster/slower, a/d left/right, x stop, space motors off, q quit.
Every drive is saved to `real_logs/` (one row per 20 ms: exactly what the brain
saw and did). Safety: no signal for 1 s -> it stops; 3 s -> motors off; a felt
bump -> it stops. Battery voltage shows if you run `circup install adafruit_max1704x`.
To try it plugged in, use option 13 (the laptop still joins BallRobot).
