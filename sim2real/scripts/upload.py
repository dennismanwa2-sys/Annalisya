"""Send the Feather's files over WiFi instead of the USB cable.

    python -m scripts.upload --password YOURPASSWORD
    python -m scripts.upload --password YOURPASSWORD --host 172.20.10.3
    python -m scripts.upload --host 172.20.10.3    (password saved with setx, see --help)

Uses CircuitPython's built-in WiFi file access ("web workflow"). Once, with the
USB cable: put settings.toml on CIRCUITPY (see hardware/settings.toml.example)
so the Feather joins your phone's hotspot. Then, with the laptop on the same
hotspot and the Feather NOT plugged into USB (USB locks the files), this sends
code.py, robot.py, remote.py, mlp.py, bno_fast.py and the brain folder.
code.py goes last: the Feather restarts with the new code when it arrives.
"""

import argparse
import base64
import os
import urllib.error
import urllib.request
from pathlib import Path

HARDWARE = Path(__file__).resolve().parent.parent / "hardware"
FILES = ["robot.py", "remote.py", "mlp.py", "bno_fast.py"]


def put(host, password, remote_path, data=None):
    req = urllib.request.Request(f"http://{host}/fs/{remote_path}", data=data or b"", method="PUT")
    req.add_header("Authorization", "Basic " + base64.b64encode(f":{password}".encode()).decode())
    with urllib.request.urlopen(req, timeout=30) as reply:
        return reply.status


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--password", default=os.environ.get("CIRCUITPY_WEB_API_PASSWORD"),
                        help="CIRCUITPY_WEB_API_PASSWORD from settings.toml (or set it once on the laptop: "
                             'setx CIRCUITPY_WEB_API_PASSWORD "..." and open a new PowerShell)')
    parser.add_argument("--host", default="circuitpython.local",
                        help="the Feather's address (Thonny prints it at start), if the name doesn't work")
    parser.add_argument("--only", nargs="*", help="send only these files (e.g. code.py)")
    args = parser.parse_args()
    if not args.password:
        parser.error("give --password, or set CIRCUITPY_WEB_API_PASSWORD on the laptop (see --help)")

    jobs = [(name, HARDWARE / name) for name in FILES]
    jobs += [(f"brain/{p.name}", p) for p in sorted((HARDWARE / "brain").iterdir()) if p.is_file()]
    jobs.append(("code.py", HARDWARE / "code.py"))  # last: it restarts the Feather
    if args.only:
        jobs = [(r, p) for r, p in jobs if r in args.only or p.name in args.only]

    try:
        if any(r.startswith("brain/") for r, _ in jobs):
            try:
                put(args.host, args.password, "brain/")  # make the folder (fine if it exists)
            except urllib.error.HTTPError:
                pass
        for remote, path in jobs:
            put(args.host, args.password, remote, path.read_bytes())
            print(f"  sent {remote} ({path.stat().st_size} bytes)")
    except urllib.error.HTTPError as error:
        reasons = {401: "wrong password (CIRCUITPY_WEB_API_PASSWORD in settings.toml)",
                   403: "wrong password (CIRCUITPY_WEB_API_PASSWORD in settings.toml)",
                   409: "the Feather's files are locked: unplug its USB cable (run it on battery)"}
        raise SystemExit(f"Failed: {reasons.get(error.code, error)}")
    except (urllib.error.URLError, OSError) as error:
        raise SystemExit(f"Can't reach the Feather at {args.host} ({error}).\n"
                         "  Is the laptop on the same hotspot as the Feather? Is the hotspot on?\n"
                         "  Try --host with the address Thonny printed (or check your phone's\n"
                         "  hotspot screen for connected devices).")
    print("Done. The Feather restarts with the new code.")


if __name__ == "__main__":
    main()
