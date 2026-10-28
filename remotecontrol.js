// remotecontrol.js — host-side keyboard & mouse injection for view+control.
//
// Replays input events that the /screen page sends (mouse move/click/scroll,
// key presses) onto this computer. It ONLY injects input — it never touches
// the camera or microphone; nothing here (or anywhere in this app) calls any
// media/getUserMedia API.
//
// Install on the host:  npm install @nut-tree-fork/nut-js
// If that package isn't installed, control is simply disabled and the screen
// stays view-only.

let nut = null;
try { nut = require("@nut-tree-fork/nut-js"); } catch { /* control disabled */ }

function createController() {
  if (!nut) {
    console.warn(
      "[remotecontrol] @nut-tree-fork/nut-js not installed — remote control is " +
      "disabled (view-only). Run `npm install @nut-tree-fork/nut-js` to enable it."
    );
    return { available: false, handle: async () => {} };
  }

  const { mouse, keyboard, Button, Key, Point, screen } = nut;
  // Make injection instant (no animated mouse travel, no key delay).
  mouse.config.mouseSpeed = 99999;
  keyboard.config.autoDelayMs = 0;

  // Cache the real screen size; viewer sends normalized 0..1 coordinates.
  let sw = 0, sh = 0;
  (async () => {
    try { sw = await screen.width(); sh = await screen.height(); } catch {}
  })();

  const BUTTON = { left: Button.LEFT, middle: Button.MIDDLE, right: Button.RIGHT };

  // Map DOM event.code -> nut Key (US layout; good enough for shortcuts/nav).
  const codeToKey = {
    Enter: Key.Enter, NumpadEnter: Key.Enter, Backspace: Key.Backspace,
    Tab: Key.Tab, Space: Key.Space, Escape: Key.Escape, Delete: Key.Delete,
    Insert: Key.Insert, CapsLock: Key.CapsLock,
    ArrowUp: Key.Up, ArrowDown: Key.Down, ArrowLeft: Key.Left, ArrowRight: Key.Right,
    Home: Key.Home, End: Key.End, PageUp: Key.PageUp, PageDown: Key.PageDown,
    Minus: Key.Minus, Equal: Key.Equal, Backquote: Key.Grave,
    BracketLeft: Key.LeftBracket, BracketRight: Key.RightBracket, Backslash: Key.Backslash,
    Semicolon: Key.Semicolon, Quote: Key.Quote, Comma: Key.Comma, Period: Key.Period, Slash: Key.Slash,
    ShiftLeft: Key.LeftShift, ShiftRight: Key.RightShift,
    ControlLeft: Key.LeftControl, ControlRight: Key.RightControl,
    AltLeft: Key.LeftAlt, AltRight: Key.RightAlt,
    MetaLeft: Key.LeftSuper, MetaRight: Key.RightSuper,
  };
  for (let i = 0; i < 26; i++) codeToKey["Key" + String.fromCharCode(65 + i)] = Key[String.fromCharCode(65 + i)];
  for (let i = 0; i <= 9; i++) { codeToKey["Digit" + i] = Key["Num" + i]; codeToKey["Numpad" + i] = Key["NumPad" + i] || Key["Num" + i]; }
  for (let i = 1; i <= 12; i++) codeToKey["F" + i] = Key["F" + i];

  const MOD_CODES = new Set(["ShiftLeft","ShiftRight","ControlLeft","ControlRight","AltLeft","AltRight","MetaLeft","MetaRight"]);
  const held = new Set(); // currently-held modifier codes

  async function toPoint(nx, ny) {
    if (!sw || !sh) { try { sw = await screen.width(); sh = await screen.height(); } catch {} }
    const x = Math.max(0, Math.min(sw - 1, Math.round(nx * sw)));
    const y = Math.max(0, Math.min(sh - 1, Math.round(ny * sh)));
    return new Point(x, y);
  }

  async function handle(msg) {
    try {
      switch (msg.kind) {
        case "move":
          await mouse.setPosition(await toPoint(msg.x, msg.y));
          break;
        case "down":
          await mouse.setPosition(await toPoint(msg.x, msg.y));
          await mouse.pressButton(BUTTON[msg.button] ?? Button.LEFT);
          break;
        case "up":
          await mouse.releaseButton(BUTTON[msg.button] ?? Button.LEFT);
          break;
        case "scroll":
          if (msg.dy > 0) await mouse.scrollDown(Math.min(10, Math.ceil(msg.dy)));
          else if (msg.dy < 0) await mouse.scrollUp(Math.min(10, Math.ceil(-msg.dy)));
          break;
        case "keydown": {
          const key = codeToKey[msg.code];
          if (MOD_CODES.has(msg.code)) {
            if (key != null) { await keyboard.pressKey(key); held.add(msg.code); }
          } else if ((held.has("ControlLeft") || held.has("ControlRight") ||
                      held.has("AltLeft") || held.has("AltRight") ||
                      held.has("MetaLeft") || held.has("MetaRight")) && key != null) {
            // Shortcut (modifier held): tap the mapped key.
            await keyboard.pressKey(key); await keyboard.releaseKey(key);
          } else if (msg.key && msg.key.length === 1) {
            // Plain printable character: type it exactly (correct symbol/case).
            await keyboard.type(msg.key);
          } else if (key != null) {
            await keyboard.pressKey(key); await keyboard.releaseKey(key);
          }
          break;
        }
        case "keyup": {
          const key = codeToKey[msg.code];
          if (MOD_CODES.has(msg.code) && key != null) { await keyboard.releaseKey(key); held.delete(msg.code); }
          break;
        }
      }
    } catch (e) {
      console.error("[remotecontrol] input error:", e.message);
    }
  }

  console.log("[remotecontrol] enabled (keyboard + mouse). No camera/mic access.");
  return { available: true, handle };
}

module.exports = { createController };
