"""4 vs 6 vs 8 legs, with real physics (scripted walking, no brain yet).

    python -m scripts.spider_compare

Walks each robot straight at 6 cm/s for 8 s and measures how smooth it is
(bob, rock, drift), how hard the servos work and roughly how much current they
draw; then asks for faster speeds to find each one's top speed. Writes
hardware/spider/spider_physics.html (3D replays + the numbers).

Results (Oct 16, MG90S-like servos 0.2 N*m, 3 joints per leg):
  at 6 cm/s     4 legs (creep)   6 legs (tripod)   8 legs (alternating 4)
  servos             12               18                 24
  weight          0.38 kg          0.51 kg            0.65 kg
  bob             1.4 mm           0.8 mm             0.6 mm
  rock            1.1 deg          0.4 deg            0.1 deg
  servos maxed      21%              0%                 0%
  comfortable top speed (servos not maxed most of the time):
                 ~6 cm/s          ~20 cm/s           ~20 cm/s
  (4 legs skids and hops above ~10 cm/s; 6 and 8 reach 30 cm/s with strained servos)
6 and 8 legs are both much smoother than 4; 8 is only a little smoother than 6
but needs 6 more servos, a second servo board and more current.
"""

import json
from pathlib import Path

from bodies.spider import SpiderParams, walk

OUT = Path("hardware/spider")
ASKED = [4, 6, 10, 15, 20, 30]     # cm/s


def main():
    stats, replays = {}, {}
    for n in (4, 6, 8):
        s, r = walk(SpiderParams(legs=n), speed=0.06, seconds=8.0)
        stats[n], replays[n] = s, r
        print({k: (float(v) if hasattr(v, "item") else v) for k, v in s.items()})
    got = {}
    for n in (4, 6, 8):
        got[n] = []
        for v in ASKED:
            s, _ = walk(SpiderParams(legs=n), speed=v / 100, seconds=6.0, record=False)
            reached = s["speed_mm_s"] / 10
            ok = (not s["fell"]) and abs(reached - v) < 0.2 * v and s["servo_maxed_pct"] < 25
            got[n].append({"v": float(reached), "ok": bool(ok)})
        print(n, "legs:", " ".join(f"{a}->{g['v']:.1f}{'' if g['ok'] else '!'}" for a, g in zip(ASKED, got[n])))
    data = {"stats": {n: {k: (float(v) if hasattr(v, "item") else v) for k, v in s.items()} for n, s in stats.items()},
            "replays": replays, "top_speed": {"asked": ASKED, "got": got}}
    page = (OUT / "physics_template.html").read_text().replace("__DATA__", json.dumps(data, separators=(",", ":")))
    (OUT / "spider_physics.html").write_text(page)
    print(f"Saved {OUT / 'spider_physics.html'} ({len(page) / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
