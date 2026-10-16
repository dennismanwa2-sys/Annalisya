"""Test the hand scan end to end on the laptop: the Feather's real WiFi server
(hardware/remote.py) with a pretend sensor turning in a 3 x 4 m room, talking
over real network sockets to scripts/hand_scan.py.

    python -m scripts.test_hand_scan
"""

import math
import socket
import subprocess
import sys
import threading
from pathlib import Path

HARDWARE = Path(__file__).resolve().parents[1] / "hardware"
sys.path.insert(0, str(HARDWARE))
import remote  # noqa: E402


class StillHardware:
    """A ball sitting still (for the server's own loop)."""

    def read_imu(self):
        return (0.0, 0.0, 9.81), (0.0, 0.0, 0.0), (0.0, 0.0, 9.81)

    def encoder_counts(self):
        return 0

    def set_motor(self, command):
        pass

    def set_servo(self, command):
        pass

    def stop(self):
        pass


class RoomScanner:
    """Turning 6 degrees per reading in the middle of a 3 x 4 m room
    (offset 0.5 m from its center); the laser sees up to 1.2 m."""

    def __init__(self):
        self.heading, self.started = 0.0, None

    def start(self, mode):
        self.started = mode

    def stop(self):
        self.started = None

    def read(self):
        self.heading = (self.heading + 6) % 360
        a = math.radians(self.heading)
        x0, y0 = 0.5, 0.0
        dists = []
        for wall, d in ((1.5, math.cos(a)), (-1.5, math.cos(a)), (2.0, math.sin(a)), (-2.0, math.sin(a))):
            pos = x0 if abs(wall) == 1.5 else y0
            if d * (wall - pos) > 0:
                dists.append((wall - pos) / d)
        dist = min(dists)
        return self.heading - 180, (dist if dist < 1.2 else -1.0)


def main():
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(("127.0.0.1", remote.PORT))
    scanner = RoomScanner()
    server = threading.Thread(target=remote.serve, daemon=True, kwargs=dict(
        hardware=StillHardware(), sock=sock, seconds=8, log=lambda *a: None,
        brain_folder=str(HARDWARE / "brain"), scanner=scanner))
    server.start()
    result = subprocess.run([sys.executable, "-m", "scripts.hand_scan", "--host", "127.0.0.1",
                             "--seconds", "4", "--no-live"], capture_output=True, text=True)
    print(result.stdout.strip() or result.stderr.strip())
    server.join(10)
    ok = "readings" in result.stdout and " 0 readings" not in result.stdout and scanner.started is None
    print("PASS" if ok else "FAIL", "(the scan stopped when the laptop said so)" if ok else "")

    # A broken laser: the laptop must get the error, and the server keep running.
    def broken():
        raise OSError("No I2C device at address: 0x29")
    sock2 = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock2.bind(("127.0.0.1", remote.PORT + 1))
    scanner2 = RoomScanner()
    scanner2.read = broken
    server2 = threading.Thread(target=remote.serve, daemon=True, kwargs=dict(
        hardware=StillHardware(), sock=sock2, seconds=6, log=lambda *a: None,
        brain_folder=str(HARDWARE / "brain"), scanner=scanner2))
    server2.start()
    import scripts.hand_scan as hs
    hs.PORT = remote.PORT + 1
    result2 = subprocess.run([sys.executable, "-c", "import sys, scripts.hand_scan as h; h.PORT = %d; "
                              "sys.argv = ['x', '--host', '127.0.0.1', '--seconds', '3', '--no-live']; h.main()"
                              % (remote.PORT + 1)], capture_output=True, text=True)
    told = "0x29" in (result2.stdout + result2.stderr)
    alive = server2.is_alive()
    print("PASS" if told and alive else "FAIL", "(a broken laser is reported to the laptop; the WiFi program keeps running)")
    return 0 if ok and told and alive else 1


if __name__ == "__main__":
    sys.exit(main())
