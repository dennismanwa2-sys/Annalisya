# What could come apart, and what holds it

The ball rolls around its axle, so the ground touches the band around the
middle (the seam) and never the poles (the hubs). Bumps hit the shell at speed,
and everything inside shakes 50 times a second when the brain's commands jitter.

| # | What could fail | What happens | Fix | Where |
|---|---|---|---|---|
| 1 | Motor hub's glue lets go of the shell | motor spins, ball stops | 3 M2x6 screws through the shell into the hub, plus epoxy (poles never touch the floor, so the heads don't matter) | `motor_hub.stl` |
| 2 | Door hub's glue lets go of the lid | frame drops on the door side | same 3 screws + epoxy | `door_hub.stl` |
| 3 | Motor shaft slips in the hub (plastic wears) | ball stops rolling | M2 set screw onto the shaft's flat | `motor_hub.stl` |
| 4 | Motor slides back out of its sleeve | shaft leaves the hub | gearbox lip + zip tie through the sleeve window; the hubs also trap the frame within ~2 mm | `yoke.stl` |
| 5 | Door lid twists open | door pin leaves its bearing | 2 strips of clear tape across the lid edge (peel off to open) | tape |
| 6 | Shell halves separate at the seam | everything falls out | epoxy at the snap tabs from inside before closing, + clear tape around the seam as a "tread" | epoxy, tape |
| 7 | Seam wears (it's the rolling band) | bumpy ride, cracks | clear packing tape tread, replace when worn | tape |
| 8 | Dowel pins walk out | pendulum or door end comes loose | press fit (3.1 mm hole) + a drop of super glue | glue |
| 9 | Servo horn screw loosens | no steering | drop of blue thread locker (or super glue, tiny) on the horn screw | thread locker |
| 10 | Servo gears strip in a crash | no steering | pendulum is carried by the pin + bearing behind, not the servo; MG90S has metal gears; spare servos (you have 4) | design |
| 11 | Boards fall off (foam tape peels) | wires pull, resets | foam tape + zip ties through the slots | `yoke.stl` |
| 12 | Jumper wires slide off the pins | motor/servo/encoder stops | a dab of hot glue on each connector | hot glue |
| 13 | Cables across the steering pivot fatigue | intermittent faults | a slack loop + one zip tie on each side of the pivot | zip ties |
| 14 | Quarters rattle / shift | noise, the weight moves | tape over the coin wells | tape |
| 15 | Battery punctured or crushed | fire risk (LiPo) | battery bay has no sharp edges; nothing metal touches it; never press it; unplug to charge if it gets hot | care |

## Still to get
- 5-minute epoxy (hubs, seam tabs)
- clear packing tape (lid lock, seam tread, coin wells)
- blue thread locker (optional; a tiny drop of super glue works)
- a 2.2 mm drill bit, or the makerspace's drill, for 6 screw holes at the poles
- 24 quarters (ballast)
- zip ties, hot glue (you may already have them)
- a spare hamster ball if one is falling apart (Kaytee Run-About 7", ~$10)
