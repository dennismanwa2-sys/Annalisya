"""Faster BNO085 reading than the Adafruit library, for the 20 ms brain loop.

The library is still used to start the chip and turn reports on. After that,
this reads the chip's messages itself: fewer I2C exchanges per message (2, or
1 with single_read, instead of 3) and no general-purpose processing, only the
reports the brain uses:

    0x01 accelerometer (m/s^2)   0x02 gyroscope (rad/s)
    0x06 gravity (m/s^2)         0x08 game rotation vector (quaternion)

Message format (SH-2 / SHTP): 4-byte header [length (15 bits, top bit =
continuation), channel, sequence], then reports. Sensor reports come on
channel 3, each batch starting with a 5-byte timestamp (0xFB).
"""

import struct

Q8, Q9, Q14 = 1 / 256, 1 / 512, 1 / 16384
SINGLE_READ_SIZE = 64


class FastBNO:
    def __init__(self, chip, single_read=False):
        self.device = chip.bus_device_obj
        self.single_read = single_read
        self.header = bytearray(4)
        self.buffer = bytearray(128)
        self.gravity = self.gyro = self.acceleration = self.quaternion = None
        self.packets = 0

    def _read_one(self):
        """Read one message into self.buffer. Returns its length, 0 if none."""
        if self.single_read:
            with self.device as i2c:
                i2c.readinto(self.buffer, end=SINGLE_READ_SIZE)
            n = (self.buffer[0] | self.buffer[1] << 8) & 0x7FFF
            if n <= 4 or n == 0x7FFF:
                return 0
            return min(n, SINGLE_READ_SIZE)
        with self.device as i2c:
            i2c.readinto(self.header)
        n = (self.header[0] | self.header[1] << 8) & 0x7FFF
        if n <= 4 or n == 0x7FFF:
            return 0
        if n > len(self.buffer):
            self.buffer = bytearray(n)
        with self.device as i2c:
            i2c.readinto(self.buffer, end=n)
        return n

    def poll(self, max_messages=8):
        """Read every waiting message (up to max_messages)."""
        for _ in range(max_messages):
            n = self._read_one()
            if not n:
                return
            self.packets += 1
            # Only sensor reports. Every read starts with a 4-byte header; after
            # the 2-read mode's header peek, the chip marks the second one as a
            # "continuation" (top bit), which is expected. With single reads, a
            # continuation is the tail of a message too long for one read: skip.
            continued = self.buffer[1] & 0x80
            if self.buffer[2] == 3 and (not continued or not self.single_read):
                self._parse(n)

    def _parse(self, n):
        b, i = self.buffer, 4
        while i < n:
            rid = b[i]
            if rid in (0xFB, 0xFA):          # timestamps
                i += 5
            elif rid in (0x01, 0x02, 0x06):  # accel, gyro, gravity: 10 bytes
                if i + 10 > n:
                    return
                x, y, z = struct.unpack_from("<hhh", b, i + 4)
                s = Q9 if rid == 0x02 else Q8
                v = (x * s, y * s, z * s)
                if rid == 0x01:
                    self.acceleration = v
                elif rid == 0x02:
                    self.gyro = v
                else:
                    self.gravity = v
                i += 10
            elif rid == 0x08:                # game rotation vector: 12 bytes
                if i + 12 > n:
                    return
                x, y, z, w = struct.unpack_from("<hhhh", b, i + 4)
                self.quaternion = (x * Q14, y * Q14, z * Q14, w * Q14)
                i += 12
            else:                            # something we don't use: skip the rest
                return

    def read(self):
        """(gravity, gyro, acceleration), newest values. Waits for the first ones."""
        self.poll()
        tries = 0
        while self.gravity is None or self.gyro is None or self.acceleration is None:
            tries += 1
            if tries > 200:
                raise RuntimeError("BNO085 sends no gravity/gyro/accel reports")
            self.poll()
        return self.gravity, self.gyro, self.acceleration
