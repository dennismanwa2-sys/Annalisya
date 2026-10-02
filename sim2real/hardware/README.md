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
