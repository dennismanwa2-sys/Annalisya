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
attachScreenShare(server, { password: PASSWORD });

server.listen(PORT, "0.0.0.0", () => {
  console.log(`\n  Screen server running.`);
  console.log(`  On this computer:   http://localhost:${PORT}/screen`);
  console.log(`  From other devices: http://<this-computer-ip>:${PORT}/screen`);
  console.log(`  (over Tailscale, use this machine's 100.x.y.z address)\n`);
});
