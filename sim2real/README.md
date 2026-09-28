# sim2real — curiosity-driven robot brain, trained in simulation

A learning project: train a small "brain" in MuJoCo using curiosity, then load it
onto a cheap real robot. The first body is a pendulum-driven rolling ball.

## Layout

```
bodies/pendulum_ball.py   the ball: physical parameters -> MuJoCo model
scripts/check_ball.py     headless sanity checks (no window)
scripts/teleop_ball.py    drive the ball with the keyboard
```

## Phase 1 — setup (Windows)

```powershell
cd sim2real
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

python -m scripts.check_ball    # prints 5 checks + simulator speed
python -m scripts.teleop_ball   # opens the viewer
```

Teleop keys (click the viewer first): arrows = drive/steer, Enter = stop,
Backspace = reset.

Phase 1 is done when the ball rolls, turns both ways, and you can see the
pendulum swing when you stop suddenly.
