# Wiring inside the ball

Picture: `wiring_plan.png` (from `python -m scripts.wiring_plan`). Pin and
connector spots on the boards are approximate, so every length has slack built
in: cut to the "cut to" length (or use the next longer cable and coil the rest).

| wire | from -> to | cut to | use |
|---|---|---|---|
| battery | battery (pendulum) -> Feather battery plug | 17 cm | battery lead + JST-PH 2-pin extension if short |
| sensor cable 1 | Feather STEMMA QT -> motor driver | 10 cm | Qwiic / STEMMA QT 100 mm |
| sensor cable 2 | motor driver -> BNO085 (on the pendulum deck) | 15 cm | Qwiic / STEMMA QT 150-200 mm |
| sensor cable 3 | BNO085 -> laser (front plate) | 6 cm | Qwiic / STEMMA QT 50-100 mm |
| encoder (4) | motor's encoder -> Feather 5, 6, 3V, GND | 13 cm | encoder's own wires or jumpers |
| motor power (2) | motor -> motor driver A terminals | 4 cm | motor's own wires, shortened |
| servo (3) | servo -> Feather 9, BAT, GND | 8 cm | servo's own cable, extra coiled + 3 short jumpers |
| driver power (2) | Feather BAT, GND -> motor driver VM, GND | 13 cm | red + black wire |

Rules:
1. **Wires to the pendulum cross at the rear steering pin.** That spot is on
   the steering axis, so a wire there barely moves when the pendulum swings
   35 degrees each way. Leave a small loop (about 2 cm) there, zip-tie the
   wire on both sides of the loop: to the yoke above, to the rear arm below.
2. Everything else: zip-tie flat along the yoke every few cm. Nothing loose
   that the pendulum or the shell could catch.
3. Match colors at every plug (the servo plug: brown = GND, red = BAT,
   orange = 9). Test with the menu (options 1, 11, 14) after wiring.
4. One layer of electrical tape around the battery; no screw tips pointing at it.

To get (if you don't have them): Qwiic / STEMMA QT cables, 100 mm x 2 and
150-200 mm x 1 (Adafruit, SparkFun); a JST-PH 2-pin battery extension cable;
small zip ties (100 mm).

## What we have (Oct 15)

- STEMMA QT cables: 5, all 11.2 cm. Fine for Feather -> driver and BNO085 ->
  laser; too short for driver -> BNO085 (needs 15 cm with the steering loop).
- Battery wire: 11 cm + 1.9 cm plug; needs 17 cm with the loop.
- Servo cable: 25.3 cm (plenty; coil the extra).

To order: 1 x STEMMA QT / Qwiic cable 200 mm, 1 x JST-PH 2-pin battery
extension (15-50 cm), small zip ties.
