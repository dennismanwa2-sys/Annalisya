"""Hand scan: turn slowly in a full circle holding the Feather (laser + BNO085),
and draw the room from the laser distances and headings.

    python -m scripts.hand_scan                          (laptop on BallRobot WiFi)
    python -m scripts.hand_scan --host 172.20.10.3       (laptop on your hotspot)
    python -m scripts.hand_scan --mode long --seconds 60
    python -m scripts.hand_scan --offset 0.20   (laser 20 cm from the turning center,
                                                 facing straight out, e.g. on a swivel chair)

The Feather runs on battery (it starts its WiFi program by itself). Hold it
level with the laser pointing out, stand in the middle of the room, and turn
slowly (about 30-60 s for a full circle). A live picture shows what it sees.
Saves real_logs/scan_<time>.csv and .png (a polar view and a top-down map).
"""

import argparse
import csv
import json
import math
import socket
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "hardware"))
from remote import PORT, unpack_scan  # noqa: E402  (hardware/remote.py)


def draw(rows, out, mode, live=None, offset=0.0):
    import matplotlib.pyplot as plt
    if live is None:
        fig = plt.figure(figsize=(13, 6.5))
        polar = fig.add_subplot(1, 2, 1, projection="polar")
        top = fig.add_subplot(1, 2, 2)
    else:
        fig, polar, top = live
        polar.clear()
        top.clear()
    # The laser sits `offset` m from the center it turns around, facing straight
    # out: what it hit is offset + distance from the center.
    hits = [(math.radians(h), d + offset) for h, d in rows if d > 0]
    misses = [math.radians(h) for h, d in rows if d <= 0]
    if hits:
        polar.scatter([a for a, _ in hits], [d for _, d in hits], s=6, c="k")
    if misses:
        polar.scatter(misses, [max([d for _, d in hits] or [1.0]) * 1.05] * len(misses), s=4, c="0.75")
    polar.set_title("What the laser saw (gray: nothing in range)")
    xs = [d * math.cos(a) for a, d in hits]
    ys = [d * math.sin(a) for a, d in hits]
    top.scatter(xs, ys, s=6, c="k")
    top.plot(0, 0, "o", color="tab:green")
    top.set_aspect("equal")
    top.grid(alpha=0.3)
    top.set_xlabel("m")
    top.set_ylabel("m")
    turned = 0.0
    for (h0, _), (h1, _) in zip(rows, rows[1:]):
        turned += (h1 - h0 + 180) % 360 - 180
    top.set_title(f"Top-down map ({mode} mode{f', offset {offset:.2f} m' if offset else ''}): {len(rows)} readings, "
                  f"turned {abs(turned):.0f} degrees")
    if live is None:
        fig.tight_layout()
        fig.savefig(out, dpi=100)
    return fig, polar, top


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="192.168.4.1",
                        help="the Feather's address (192.168.4.1 on BallRobot; on your hotspot "
                             "the one it prints, e.g. 172.20.10.3)")
    parser.add_argument("--mode", choices=["normal", "long"], default="normal",
                        help="normal: ~30 readings/s; long: ~5/s, more sensitive, reaches farther")
    parser.add_argument("--seconds", type=float, default=60)
    parser.add_argument("--no-live", action="store_true", help="no live picture (just save at the end)")
    parser.add_argument("--offset", type=float, default=0.0,
                        help="m from the center it turns around to the laser (facing straight out)")
    args = parser.parse_args()

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setblocking(False)
    address = (args.host, PORT)
    start_msg = json.dumps({"scan": args.mode}).encode()
    rows, last_seq, lost = [], None, 0
    live = None
    if not args.no_live:
        import matplotlib.pyplot as plt
        plt.ion()
        fig = plt.figure(figsize=(13, 6.5))
        live = (fig, fig.add_subplot(1, 2, 1, projection="polar"), fig.add_subplot(1, 2, 2))
    print(f"Asking the Feather at {args.host} to scan ({args.mode} mode). Turn slowly in a circle; "
          f"Ctrl+C to stop early.")
    t0 = last_send = last_draw = time.time()
    heard = False
    try:
        while time.time() - t0 < args.seconds:
            now = time.time()
            if now - last_send > 0.5:   # also keeps the link alive
                sock.sendto(start_msg, address)
                last_send = now
            while True:
                try:
                    packet, _ = sock.recvfrom(4096)
                except (BlockingIOError, ConnectionResetError, OSError):
                    break
                if packet[:4] == b"SERR":
                    raise SystemExit("The Feather says the scan failed: "
                                     + packet[4:].decode(errors="replace")
                                     + "\n  Check the STEMMA QT cables (laser, motion sensor), "
                                       "then unplug and replug the battery.")
                parsed = unpack_scan(packet)
                if parsed is None:
                    continue
                seq, heading, distance = parsed
                if last_seq is not None and seq > last_seq + 1:
                    lost += seq - last_seq - 1
                last_seq = seq
                rows.append((heading, distance))
                if not heard:
                    print("  Readings arriving.")
                    heard = True
            if not heard and now - t0 > 5:
                raise SystemExit("No readings from the Feather. Is the laptop on the same WiFi "
                                 "(BallRobot, or your hotspot with --host)? Is the Feather on battery?")
            if live and now - last_draw > 0.5 and rows:
                draw(rows, None, args.mode, live, args.offset)
                live[0].canvas.draw_idle()
                plt.pause(0.01)
                last_draw = now
            time.sleep(0.01)
    except KeyboardInterrupt:
        pass
    finally:
        for _ in range(3):
            sock.sendto(b'{"scan": false}', address)
    stamp = time.strftime("%Y-%m-%d_%H-%M-%S")
    folder = Path("real_logs")
    folder.mkdir(exist_ok=True)
    with open(folder / f"scan_{stamp}.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["heading_deg", "distance_m"])
        writer.writerows(rows)
    out = folder / f"scan_{stamp}.png"
    draw(rows, out, args.mode, offset=args.offset)
    hits = [d for _, d in rows if d > 0]
    print(f"{len(rows)} readings ({lost} lost on WiFi); {len(hits)} saw something, "
          f"farthest {max(hits) if hits else 0:.2f} m")
    print(f"Saved {folder / f'scan_{stamp}.csv'} and {out}")


if __name__ == "__main__":
    main()
