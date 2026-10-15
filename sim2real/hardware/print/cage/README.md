# Outdoor cage (design B)

A soccer-ball cage around the hamster ball, so the ball rolls on the cage and
the plastic stays scratch-free outside. Made by `python -m scripts.make_cage`.
Picture: `cage_parts.png`.

- 206 mm across (the hamster ball is ~180 mm); about 160 g in all.
- Two halves held by two stretchy TPU bands, one at each end of the axle.
  Take the bands off and the halves pull apart, so you can lift the ball out and clean.
- 6 TPU pads (in 3 opposite pairs of pentagons) press lightly on the hamster
  ball. They hold it in the middle and soak up hits. Everything else stays open
  for air, the laser and the camera.

## 0. Measure first (the pads depend on it)

Wrap a string around the **middle of the hamster ball** (not over the door),
mark where it meets itself and measure the string. **Diameter = length ÷ 3.1416.**
Send me that number and I'll regenerate the parts (`--shell-d`). The files here
assume 180 mm.

## 1. Print

| Part | Qty | Material | How |
|---|---|---|---|
| `cage_half_a.stl` + `cage_half_b.stl` (or `cage_half.stl` twice) | 1 each | PETG | One half per plate. A and B are the same shape, only the pad dimples sit in different pentagons; either option makes a matching pair. Flat seam face down. **Organic supports, build plate only** (for the top of the dome). 4 perimeters (struts are 4 mm, so they come out solid). Long side along the bed's 250 mm direction. |
| `cage_pad.stl` | 6 (+1 spare) | TPU 95A | Flat side down, no supports. **2 perimeters, 15% gyroid infill**, 3 top / 3 bottom layers, 20-30 mm/s. Less infill = squishier. |
| `cage_band.stl` | 2 (+2 spare) | TPU 95A | Flat, 100% infill. |
| `cage_pin.stl` | 4 | PETG | Standing up. |

TPU at the library: the UMN makerspaces support PLA, PETG and TPU, and you can
bring your own spool. Long prints are best somewhere that doesn't pause them
overnight (Walter pauses when staff leave).

## 2. Put it together

1. **Pins:** glue the 4 pins into the 4 small holes on ONE half's seam face (a dot
   of superglue). They slide into the other half's holes and line the halves up.
2. **Pads:** find the pentagons with **a small dimple on every corner** (3 on
   each half). Push a pad into each one from the outside, flat side in. Squeeze
   the inner lip through the window until it pops in, so the flange sits in its
   recess and the outside is smooth.
3. **Ball:** set the hamster ball into the half with the pins so its **axle ends (the door's center
   and the opposite hub) point at the two T-posts**. The seam must run through
   both axle ends; that keeps the posts off the ground when driving.
4. **Close:** put the other half on (pins into holes; turn it until they line up). Stretch a band over the two T-post
   heads at each end.
5. **Check:** shake it. The ball shouldn't rattle, and the pads should be lightly squished.
   - If it rattles: print the pads with more infill, or remeasure the ball.
   - If the halves won't close: the pads are too thick. Remeasure the ball.

## 3. Driving with the cage

Simulation (Oct 15, best of several motor settings):

| | plain ball | caged |
|---|---|---|
| climbs slopes up to | ~10° | ~6° |
| 0 → 0.5 m/s | 0.27 s | 0.89 s |

The bigger, heavier ball is slower to speed up. Paths, pavement and short grass
are fine; long grass and hills will be hard. The driving brain was trained on
the plain ball, so it needs retraining for the caged size before outdoor runs.

**Water:** the hamster ball has air slots. Keep it out of rain and puddles
unless the slots are covered.
