"""Drive the real ball from the laptop over WiFi, and save everything it reports.

1. Turn the ball on (battery, no USB cable): it makes a WiFi network called
   BallRobot (password: rollball). Connect the laptop to it.
2. From the sim2real folder:
       python -m scripts.remote
3. Keys (no Enter needed):
       w / s   faster / slower (1 rad/s steps, + is forward)
       a / d   turn left / right (0.3 rad/s steps)
       x       stop (goal speed 0, turn 0), stays connected
       space   motors off
       q       quit (motors off)
Each drive is saved to real_logs/<date-time>.csv: one row per 20 ms step with
exactly what the brain saw and did, for comparing with the simulation.
"""

import csv
import json
import socket
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "hardware"))
from remote import PORT, unpack  # noqa: E402  (hardware/remote.py)

BALL_IP = "192.168.4.1"
FRAME_NAMES = ["gravity_x", "gravity_y", "gravity_z", "gyro_x", "gyro_y", "gyro_z",
               "accel_x", "accel_y", "accel_z", "drive_speed", "last_drive", "last_steer"]
COLUMNS = (["time", "goal_speed", "goal_turn", "bumps", "battery_v"] + FRAME_NAMES
           + ["drive_cmd", "steer_cmd", "bump_chance"])


class Link:
    """The laptop's end of the WiFi link."""

    def __init__(self, host=BALL_IP, port=PORT):
        self.address = (host, port)
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setblocking(False)
        self.speed = self.turn = 0.0
        self.last_seq = None
        self.lost = 0
        self.bumps = 0

    def send_goal(self):
        self.sock.sendto(json.dumps({"speed": self.speed, "turn": self.turn}).encode(), self.address)

    def send_stop(self):
        self.sock.sendto(b'{"stop": true}', self.address)

    def receive(self):
        """Everything that arrived: list of (status, records)."""
        out = []
        while True:
            try:
                packet, _ = self.sock.recvfrom(4096)
            except (BlockingIOError, ConnectionResetError, OSError):
                break
            parsed = unpack(packet)
            if parsed is None:
                continue
            seq, status, records = parsed
            if self.last_seq is not None and seq > self.last_seq + 1:
                self.lost += seq - self.last_seq - 1
            self.last_seq = seq
            if int(status[3]) > self.bumps:  # the ball felt a bump: forget the goal
                self.bumps = int(status[3])
                self.speed = self.turn = 0.0
            out.append((status, records))
        return out

    def key(self, k):
        """Apply one key. Returns False to quit."""
        if k == "w":
            self.speed = min(self.speed + 1, 8)
        elif k == "s":
            self.speed = max(self.speed - 1, -8)
        elif k == "a":
            self.turn = round(min(self.turn + 0.3, 1.2), 1)
        elif k == "d":
            self.turn = round(max(self.turn - 0.3, -1.2), 1)
        elif k == "x":
            self.speed = self.turn = 0.0
        elif k == " ":
            self.speed = self.turn = 0.0
            self.send_stop()
            return None
        elif k == "q":
            return False
        return True


def read_key():
    """One key press if there is one, without waiting (Windows, Mac, Linux)."""
    try:
        import msvcrt
        if msvcrt.kbhit():
            return msvcrt.getwch().lower()
        return None
    except ImportError:
        import select
        if select.select([sys.stdin], [], [], 0)[0]:
            return sys.stdin.read(1).lower()
        return None


def main():
    raw = sys.platform != "win32" and sys.stdin.isatty()
    if raw:  # keys without Enter on Mac/Linux
        import termios
        import tty
        old = termios.tcgetattr(sys.stdin)
        tty.setcbreak(sys.stdin.fileno())
    link = Link()
    log_dir = Path("real_logs")
    log_dir.mkdir(exist_ok=True)
    path = log_dir / (datetime.now().strftime("%Y-%m-%d_%H-%M-%S") + ".csv")
    print(__doc__.split("3. Keys")[1].split("Each drive")[0])
    print(f"Saving to {path}. Connecting to the ball at {BALL_IP}...")
    sending = True  # space = motors off until the next w/s/a/d/x
    rows, last_status, last_heard = 0, None, None
    next_send = next_print = 0.0
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(COLUMNS)
        try:
            while True:
                k = read_key()
                if k:
                    result = link.key(k)
                    if result is False:
                        break
                    sending = result is not None
                now = time.monotonic()
                if sending and now >= next_send:
                    link.send_goal()
                    next_send = now + 0.1
                elif not sending and now >= next_send:
                    link.send_stop()
                    next_send = now + 0.5
                for status, records in link.receive():
                    last_status, last_heard = status, now
                    for i, r in enumerate(records):
                        t = status[0] - 0.02 * (len(records) - 1 - i)
                        writer.writerow([f"{t:.3f}"] + [f"{v:.4g}" for v in status[1:5]]
                                        + [f"{v:.5g}" for v in r])
                        rows += 1
                if now >= next_print:
                    next_print = now + 0.25
                    if last_status is None:
                        line = "no answer from the ball yet (connected to BallRobot WiFi?)"
                    else:
                        t, gs, gt, bumps, volts, slow, speed, turn = last_status
                        age = now - last_heard
                        line = (f"goal speed {link.speed:+.0f} turn {link.turn:+.1f} "
                                f"{'' if sending else '(MOTORS OFF) '}| "
                                f"ball: speed {speed:+5.1f} turn {turn:+5.2f} | bumps {int(bumps)} | "
                                f"battery {volts:.2f} V | step {slow:4.1f} ms | lost {link.lost}"
                                + ("  ** NO SIGNAL **" if age > 0.5 else ""))
                    print("\r" + line.ljust(118), end="", flush=True)
                time.sleep(0.005)
        except KeyboardInterrupt:
            pass
        finally:
            for _ in range(3):
                link.send_stop()
            if raw:
                termios.tcsetattr(sys.stdin, termios.TCSADRAIN, old)
    print(f"\nMotors off. Saved {rows} steps to {path}")


if __name__ == "__main__":
    main()
