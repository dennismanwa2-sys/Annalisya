# Ball design notes (real build)

## Shell: Kaytee Run-About Ball, 7"

- Outside diameter: **177.8 mm** (measured).
- Wall: about as thick as an ID card, **~0.8 mm** → inside diameter **~176 mm**.
- Twist-lock door: **95 mm** opening, with a molded dot at its center. The
  opposite end has a matching dot on the inside: the two **poles**.
- Seam around the middle with small tabs. Once snapped together, the halves
  **don't come apart**. We have two balls: one already snapped together, one
  with its halves still separate.
- Weight: **0.49 lb = 222 g** (whole shell with door). The sim used 150 g;
  updated to 220 g. The no-laser Brain G still scores about the same with it
  (practiced goals 82%, new goals 49%).
- Vent slots in a ring around the shell.

## Layout

- **Axle through the two poles** (door center ↔ opposite center).
  - Door/lid end: a small 693ZZ bearing in a printed hub glued at the lid's
    center dot, so twisting the lid off takes that axle end with it.
  - Opposite end: printed hub glued at the inside center dot; the N20 motor's
    D-shaft plugs into it.
- **Frame** hangs from the axle (pendulum). It must fit within a sphere of
  radius ~83 mm around the center (inside radius 88 mm minus 5 mm clearance),
  since it swings and tilts.
- **Assembly: build it into the unsnapped ball.** Put the axle hubs and the
  whole frame in place with the halves open, then snap them shut (permanent).
  The frame no longer has to fit through the 95 mm door, which makes the design
  much easier. Everything that needs reaching later (battery, USB port, power
  switch) must sit where a hand or cable gets to it through the door. The
  snapped ball is the spare, for tests and for a second try.
- *Fallback, through the 95 mm door:* the yoke (motor + servo + bearing
  holder) is long along the axle (~170 mm) but narrow (<90 mm), so it slides in
  end-first. The bob (battery, Feather, BNO085, ballast) goes in second and
  bolts on inside.
- **No distance laser** in this shell: the VL53L0X reads the shell itself
  (measurements.md). Walls are found by the learned bump sense instead.
- The frame stays upright (pendulum), so a future camera can ride on it and
  look out through the clear shell.
