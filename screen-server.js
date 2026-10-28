// screen-server.js — standalone launcher for the view-only screen feature.
//
// Runs ONLY the screen streaming, with none of Anna's other dependencies
// (no Supabase, Anthropic, or Google keys needed). Use this when you just
// want to view this computer's screen from another device.
//
//   node screen-server.js      (or: npm run screen)
//
// Requires APP_PASSWORD to be set — in a .env file in this folder, or as an
// environment variable. The password is what stops anyone who reaches the
// page from seeing your screen, so it must be set.

require("dotenv").config();
const express = require("express");
const http = require("http");
const { attachScreenShare } = require("./screenshare");
const { createWatcher } = require("./screenwatch");
const { createPushover } = require("./pushover");
const { createBrain } = require("./brain");
const { createController } = require("./remotecontrol");

const PASSWORD = process.env.APP_PASSWORD;
if (!PASSWORD) {
  console.error(
    "\n  APP_PASSWORD is not set.\n\n" +
    "  Create a file named .env in this folder containing one line:\n\n" +
    "      APP_PASSWORD=choose-a-strong-password\n\n" +
    "  then run this again. (No spaces around the = sign.)\n"
  );
  process.exit(1);
}

const app = express();
app.get("/", (_req, res) => res.redirect("/screen"));
app.get("/screen", (_req, res) => res.sendFile(__dirname + "/screen.html"));

const PORT = process.env.SCREEN_PORT || process.env.PORT || 3000;
const server = http.createServer(app);

// Live screen stream. We hold the handle so the note-taking watcher can read
// frames and push notes back to the page.
let share;
const pushover = createPushover();
const brain = createBrain();
const controller = createController();
// Remote control is on only when the input library is installed AND not
// explicitly disabled. Set SCREEN_CONTROL=off to force view-only.
const controlEnabled = controller.available && process.env.SCREEN_CONTROL !== "off";
const watcher = createWatcher({
  getLatestFrame: () => share && share.getLatestFrame(),
  broadcast: (obj) => share && share.broadcastJSON(obj),
  pushover,
  getBrainText: () => brain.getText(),
});

share = attachScreenShare(server, {
  password: PASSWORD,
  // Control messages from the /screen page (toggle auto-notes, edit instruction).
  onMessage: (msg, broadcastJSON) => {
    if (msg && msg.type === "watch") {
      watcher.configure(
        { enabled: msg.enabled, instruction: msg.instruction },
        broadcastJSON
      );
    } else if (msg && msg.type === "clear-session") {
      watcher.clearSession(broadcastJSON);
    } else if (msg && msg.type === "input") {
      // Keyboard/mouse control from the viewer. Ignored if control is off.
      if (controlEnabled) controller.handle(msg);
    } else if (msg && msg.type === "hello") {
      // Page asks whether control is available, to show/hide the toggle.
      broadcastJSON({ type: "capabilities", control: controlEnabled });
    }
  },
});

server.listen(PORT, "0.0.0.0", async () => {
  console.log(`\n  Screen server running.`);
  console.log(`  On this computer:   http://localhost:${PORT}/screen`);
  console.log(`  From other devices: http://<this-computer-ip>:${PORT}/screen`);
  console.log(`  (over Tailscale, use this machine's 100.x.y.z address)`);
  console.log(`  Model for auto-notes: ${process.env.SCREEN_MODEL || "claude-opus-5-5"}`);
  console.log(`  Remote control: ${controlEnabled ? "ENABLED (keyboard + mouse)" : "off (view-only)"}`);
  try {
    const b = await brain.reload();
    console.log(`  Brain: ${b.files} file(s), ${b.chars} chars of reference notes loaded.\n`);
  } catch (e) {
    console.log(`  Brain: none loaded (${e.message}).\n`);
  }
});
