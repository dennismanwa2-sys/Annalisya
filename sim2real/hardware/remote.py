"""Drive the ball over WiFi, and send back what it's doing.

The Feather makes its own WiFi network (BallRobot / password rollball). A
laptop on that network runs scripts/remote.py, which sends goals and saves
everything the ball reports.

Laptop -> ball (UDP port 5005, JSON, about 10 times a second):
    {"speed": 3.0, "turn": 0.3}     goal (rad/s of the motor, rad/s of turning)
    {"stop": true}                  stop driving (motors off)
    {"scan": "normal" or "long"}    hand scan: send heading + laser distance
    {"scan": false}                 stop the hand scan
Ball -> laptop (to whoever sent the last message), every 5 steps (0.1 s):
    b"BALL", sequence number, then little-endian floats:
    status (8): time, goal speed, goal turn, bumps felt, battery volts (nan if
                unknown), slowest step (ms), measured speed, measured turn
    5 records (15 each): the brain's newest frame (12 numbers, exactly what it
                saw), motor command, steer command, bump chance
  During a hand scan, also every new laser reading (~3-30 a second):
    b"SCAN", sequence number, heading (degrees), distance (m, -1 = nothing)
  and if the scan fails (the WiFi program keeps running): b"SERR" + the error

Safety: no message for 1 s -> goal becomes "stop"; for 3 s -> motors off. A
felt bump holds "stop" for 1 s. Tipping over turns the motors off.
"""

import json
import struct
import time

import robot

PORT = 5005
SSID, PASSWORD = "BallRobot", "rollball"
RECORDS = 5
STATUS_FLOATS, RECORD_FLOATS = 8, 15
LINK_STOP_S, LINK_OFF_S, BUMP_HOLD_S = 1.0, 3.0, 1.0


def open_network(log):
    import socketpool
    import wifi
    wifi.radio.start_ap(SSID, PASSWORD)
    pool = socketpool.SocketPool(wifi.radio)
    sock = pool.socket(pool.AF_INET, pool.SOCK_DGRAM)
    sock.bind(("0.0.0.0", PORT))
    log("  WiFi network '%s' (password %s) is up. Ball address: %s"
        % (SSID, PASSWORD, wifi.radio.ipv4_address_ap))
    return sock


def serve(hardware, battery=None, sock=None, seconds=None, log=print, brain_folder="brain",
          light=None, scanner=None):
    """Run until Ctrl+C (or `seconds`). battery: a function returning volts.
    light: a function taking a color name, for the Feather's status light.
    scanner: for hand scans, has start(mode), stop(), and read() -> (heading
    degrees, distance m or -1) for each new laser reading, else None."""
    light = light or (lambda color: None)
    if sock is None:
        sock = open_network(log)
    sock.settimeout(0)  # never wait for messages
    ball = robot.Robot(hardware, brain_folder)
    buf = bytearray(256)
    peer, last_heard, bump_until = None, -1e18, -1e18
    connected = False
    speed_goal = turn_goal = 0.0
    active = False
    bumps, tipped, seq, slowest = 0, 0, 0, 0.0
    volts, next_battery = float("nan"), 0
    scanning, scan_seq = None, 0
    records = []
    start = last = time.monotonic_ns()
    log("  Waiting for the laptop (scripts/remote.py). Ctrl+C to stop.")
    light("green")
    try:
        while seconds is None or time.monotonic_ns() - start < seconds * 1e9:
            now = time.monotonic_ns()
            dt = max((now - last) / 1e9, 0.005)
            last = now

            # 1. Messages from the laptop (all that are waiting).
            while True:
                try:
                    n, addr = sock.recvfrom_into(buf)
                except OSError:
                    break
                try:
                    msg = json.loads(str(bytes(buf[:n]), "utf-8"))
                except ValueError:
                    continue
                if not connected:
                    log("  Laptop connected:", addr)
                    light("blue")
                    connected = True
                peer, last_heard = addr, now
                if "scan" in msg:  # hand scan on/off (not while driving)
                    mode = msg["scan"] if scanner and not active else None
                    if mode != scanning:
                        if scanning:
                            scanner.stop()
                        scanning = None
                        if mode:
                            try:
                                scanner.start(mode)
                                scanning = mode
                                log("  Hand scan:", mode)
                            except Exception as error:  # tell the laptop, keep running
                                scan_error(sock, addr, error, log)
                    continue
                if msg.get("stop"):
                    if active:
                        hardware.stop()
                    active = False
                else:
                    speed_goal = robot.clip(float(msg.get("speed", 0.0)), -8.0, 8.0)
                    turn_goal = robot.clip(float(msg.get("turn", 0.0)), -1.2, 1.2)
                    if not active:
                        ball.reset()
                        active = True

            # 2. Safety.
            quiet = (now - last_heard) / 1e9
            if quiet > LINK_STOP_S or now < bump_until:
                speed_goal = turn_goal = 0.0
            if quiet > LINK_OFF_S:
                if scanning:
                    scanner.stop()
                    scanning = None
                if active:
                    hardware.stop()
                    active = False
                if connected:
                    log("  Laptop gone.")
                    light("green")
                    connected = False

            # 3. Think and act (or just watch, when not driving).
            if active:
                ball.goal(speed=speed_goal, turn=turn_goal)
                drive, steer, chance, bumped = ball.step(dt)
                frame = ball.frames[-1]
                if bumped:
                    bumps += 1
                    bump_until = now + int(BUMP_HOLD_S * 1e9)
                tipped = tipped + 1 if -frame[2] < 0.3 else 0
                if tipped > 25:
                    hardware.stop()
                    active = False
            else:
                frame = ball.frame(dt)
                drive = steer = chance = 0.0
                if scanning and peer is not None:
                    try:
                        reading = scanner.read()
                    except Exception as error:  # e.g. a loose cable: stop the scan only
                        scan_error(sock, peer, error, log)
                        scanner.stop()
                        scanning, reading = None, None
                    if reading is not None:
                        try:
                            sock.sendto(b"SCAN" + struct.pack("<Iff", scan_seq, *reading), peer)
                        except OSError:
                            pass
                        scan_seq += 1

            # 4. Report every 5 steps.
            if battery and now >= next_battery:
                next_battery = now + 1_000_000_000
                try:
                    volts = battery()
                except Exception:
                    volts = float("nan")
            records.append(frame + [drive, steer, chance])
            if len(records) == RECORDS:
                if peer is not None:
                    speed, turn = ball.features() if active else (frame[9] * 15.0, 0.0)
                    status = [(now - start) / 1e9, speed_goal, turn_goal, bumps, volts,
                              slowest, speed, turn]
                    values = status + [v for r in records for v in r]
                    packet = b"BALL" + struct.pack("<I%df" % len(values), seq, *values)
                    try:
                        sock.sendto(packet, peer)
                    except OSError:
                        pass
                    seq += 1
                records = []
                slowest = 0.0

            used = (time.monotonic_ns() - now) / 1e6
            slowest = max(slowest, used)
            rest = 0.02 - (time.monotonic_ns() - now) / 1e9  # one step every 20 ms
            if rest > 0:
                time.sleep(rest)  # (sleeping lets WiFi do its work)
    except KeyboardInterrupt:
        pass
    finally:
        if scanning:
            scanner.stop()
        hardware.stop()
        log("  Stopped. Bumps felt: %d." % bumps)


def scan_error(sock, peer, error, log):
    """A hand-scan problem: log it and send it to the laptop as b"SERR" + text."""
    text = "%s: %s" % (type(error).__name__, error)
    log("  Hand scan error:", text)
    try:
        sock.sendto(b"SERR" + text.encode()[:200], peer)
    except OSError:
        pass


def unpack_scan(packet):
    """Laptop side: a hand-scan packet -> (seq, heading degrees, distance m or -1)."""
    if packet[:4] != b"SCAN" or len(packet) != 16:
        return None
    return struct.unpack("<Iff", packet[4:])


def unpack(packet):
    """Laptop side: packet -> (seq, status list, list of record lists)."""
    if packet[:4] != b"BALL":
        return None
    count = (len(packet) - 8) // 4
    seq, *values = struct.unpack("<I%df" % count, packet[4:])
    status = values[:STATUS_FLOATS]
    rest = values[STATUS_FLOATS:]
    records = [rest[i:i + RECORD_FLOATS] for i in range(0, len(rest), RECORD_FLOATS)]
    return seq, status, records

