# Thursday: soldering the Feather's headers

The only thing to solder: the two black header strips onto the Feather.
Every hole along both long edges gets a pin. No wiring decisions now: the wires
plug onto the pins later, and the pin names are printed on the board.

## Which way the pins point (different from Adafruit's guide)
The Feather gets taped flat by its **back** onto the frame, so the pins must
stick out of the **chip side** (the side with the USB-C port, the battery plug
and the printed pin names):

    pins stick UP here     | | | | | | |
    black plastic          ===============
    Feather, chip side up  [USB][chips]           <- labels readable
    solder joints here     . . . . . . .          <- the flat back side

## Steps
1. Ask staff for an iron at about 350 C, a damp sponge or brass wool, and
   thin solder. Glasses on, fume fan on.
2. Push a strip into one long edge **from the chip side**: long pins up,
   black plastic flat against the chip side, short ends poking out the back.
   Same for the other strip. If a strip is longer than the row, snap off the
   extra pins with pliers.
3. Turn the board over (back side up). Prop it level with putty or the
   staff's board holder so the strips stay straight and the board doesn't rest
   on its USB or battery plug.
4. Each joint: touch the iron tip to the pin AND the copper ring together
   (1-2 s), feed solder into the joint (not onto the iron) for ~1 s, take the
   solder away, then the iron. Good joint = small shiny cone around the pin.
   Two neighbors joined by a blob = a bridge: ask staff for solder wick.
5. Do ONE pin at each end of a strip first, check the strip stands straight,
   reheat to fix if not, then do the rest.
6. Done: plug into the laptop, run option 1 in Thonny. Same chips as before
   means nothing got damaged.

## What plugs onto which pin later (no solder, jumper wires)
| Feather pin | goes to |
|---|---|
| D5 | motor encoder A |
| D6 | motor encoder B |
| 3V | encoder power (VCC) |
| GND | encoder ground, servo brown wire, motor driver GND |
| D9 | servo signal (orange) |
| BAT | servo red wire, motor driver VM (power for the motor) |
