# Printing the ball's insides

Made by `python -m scripts.make_frame` (sizes at the top of that file; the ones
marked MEASURE get checked with calipers / the fit-test card first).
`frame_preview.png` shows how it all sits in the ball.

| file | what | print |
|---|---|---|
| `fit_test.stl` | print this FIRST: tells us how tight your printer makes holes | flat, no supports, ~40 min |
| `yoke.stl` | hangs on the axle: motor, servo, Feather, motor driver, door pin | WAIT for the motor (its size); as is, supports on, ~2 h |
| `pendulum_top.stl` | deck + the 2 arms (servo arm, rear bearing); BNO085 on top | **ready** (v3, Oct 14); as is (deck on the bed), **no supports** |
| `pendulum_bottom.stl` | coin wells, battery bay (61 x 37 x 7 battery), laser plate; the top screws onto it (4 x M2x8) | **ready** (v3, Oct 14); as is, **no supports** |
| `motor_hub.stl` | glued inside the shell opposite the door; motor shaft plugs in | WAIT for the motor (shaft fit); as is, no supports |
| `door_hub.stl` | glued inside the door lid; holds a 693ZZ bearing | **ready**; as is, no supports |
| `feather_cover.stl` | tunnel over the Feather + its jumper plugs; 2 screws M2x6 + its zip ties | print WITH the yoke; lid down as is, supports on |
| `driver_cover.stl` | tunnel over the motor driver; held by the driver's zip ties over its lid | print WITH the yoke; lid down as is, supports on |

PrusaSlicer: PLA, 0.2 mm layers, **4 perimeters (walls)**, **25% infill**
(gyroid), **brim on** (stops corners lifting), nozzle 215 C. The fit-test card,
printed with defaults, started splitting at its edges: these settings make the
frame parts much tougher. Ask staff if the printer has a "Strength" or
"0.20mm STRUCTURAL" profile and use that as the starting point.

## Making parts strong (lessons from the test prints)

- Thin features break: a 3 mm post and a 1.6 mm hook snapped. Everything that
  carries load is now 4 mm or thicker, and there are no hooks.
- Use **PETG** for the frame parts if the makerspace has it: it bends before it
  breaks, PLA snaps. With PLA: 5 perimeters and 40% infill for `pendulum_top`
  and `yoke` (they carry the weight), 4 perimeters / 25% for the rest.
- Parts print flat with no supports now; just peel the brim off.

## Assembly order (once printed)
1. Press a dowel pin into the yoke's door-pin block (10 mm in). Press one 693ZZ
   bearing into `door_hub` and one into the pendulum's rear arm.
2. Slide the motor into the yoke's sleeve (encoder end last) until the gearbox
   stops at the lip. Push `motor_hub` onto the D-shaft.
3. Servo into the yoke's pocket from the front, two tab screws.
4. Pendulum: battery (one layer of electrical tape around it) into the bottom
   part's bay, against the side wall; 6 quarters in each well, tape over them.
   Top part on, 4 screws M2x8. Screw the cross horn into its recess (long arms vertical), put it on the
   servo's spline with the servo centered, then push the second dowel pin in from
   behind, through the rear bearing, into the yoke.
5. Tape the Feather (pins up, USB-C toward the door) and the motor driver on the
   back of the yoke; plug the jumper wires on. Hook each cover over the yoke's
   top edge and swing it down over its board; zip-tie through the slots, over
   the cover's lid (the walls have notches for the ties). Feather cover: also 2
   M2x6 screws through its tabs. Wrap the battery in one layer of electrical
   tape. Zip-tie the wires along the yoke; leave slack only where they go to
   the pendulum (it swings 35 degrees each way). BNO085 flat on the pendulum deck, x arrow
   forward; laser on the front plate.
6. Into the open ball halves: epoxy `motor_hub` on the center dot opposite the
   door and `door_hub` on the lid's center dot, with the frame in place so they
   line up. Let it cure 24 h, then snap the halves shut.
