// screenshare.js — view-only screen streaming for Annalisya.
//
// Runs ON the host computer (the machine Anna runs on). It captures the
// screen and streams JPEG frames over a WebSocket to the /screen page you
// open on another device. View-only: no input is sent back to the host.
//
// Smoothness levers (see makeCapturer + the loop below):
//   - fast native backend (node-screenshots) with a slow fallback
//   - per-client backpressure (never queue faster than the viewer can draw)
//   - identical-frame skipping (don't resend a static screen)
//   - adaptive JPEG quality + optional downscale to cap bandwidth
//
// Install on the host:  npm install ws node-screenshots
//   (node-screenshots ships prebuilt binaries; if it won't install,
//    `npm install screenshot-desktop` is used as a slower fallback.)

const { WebSocketServer } = require("ws");

// ---- Capture backend -------------------------------------------------------
// Try the fast native backend first, then fall back to the slow one.
// A capturer is: async () => ({ jpeg: Buffer, width, height }) | null
function makeCapturer({ maxWidth = 1600, quality = 60 } = {}) {
  // Backend 1: node-screenshots (Rust/napi, uses native OS capture APIs).
  try {
    const { Monitor } = require("node-screenshots");
    let optionalSharp = null;
    try { optionalSharp = require("sharp"); } catch { /* resize disabled */ }

    return async function captureFast() {
      const mon = Monitor.all()[0]; // primary monitor
      if (!mon) return null;
      const image = await mon.captureImage();
      let width = image.width, height = image.height;

      if (optionalSharp && width > maxWidth) {
        // Downscale with sharp when available — the single biggest
        // bandwidth win on high-res displays.
        const png = await image.toPng();
        const out = await optionalSharp(png)
          .resize({ width: maxWidth })
          .jpeg({ quality })
          .toBuffer({ resolveWithObject: true });
        return { jpeg: out.data, width: out.info.width, height: out.info.height };
      }
      // node-screenshots' toJpeg() takes a boolean (copyOutputData), NOT a
      // quality number — passing a number crashes the native binding. Quality
      // control needs sharp (the branch above); here we use the default.
      const jpeg = await image.toJpeg();
      return { jpeg, width, height };
    };
  } catch { /* fall through */ }

  // Backend 2: screenshot-desktop (spawns a native helper per frame — slower,
  // but dependency-light and very portable). No resize/quality control here.
  try {
    const screenshot = require("screenshot-desktop");
    return async function captureSlow() {
      const jpeg = await screenshot({ format: "jpg" });
      return { jpeg, width: 0, height: 0 };
    };
  } catch {
    return null;
  }
}

// ---- Wire the WebSocket server onto the existing HTTP server ---------------
function attachScreenShare(server, opts = {}) {
  const {
    path = "/ws/screen",
    password = process.env.APP_PASSWORD,
    targetFps = 15,       // upper bound; real rate adapts to capture + network
    // Higher quality = clearer text for the note-taker to read. Tune via env.
    quality = Number(process.env.SCREEN_QUALITY) || 80, // JPEG quality 1-100
    maxWidth = Number(process.env.SCREEN_MAXWIDTH) || 1920, // downscale wider frames (needs sharp)
  } = opts;

  const capture = makeCapturer({ maxWidth, quality });
  const wss = new WebSocketServer({ noServer: true });

  if (!capture) {
    console.warn(
      "[screenshare] No capture backend available. " +
      "Run `npm install node-screenshots` (or screenshot-desktop) on the host."
    );
  }

  // Authenticate during the HTTP upgrade so an unauthorized socket is never
  // opened. Password comes in as a query param, same scheme as the REST API.
  server.on("upgrade", (req, socket, head) => {
    let url;
    try { url = new URL(req.url, "http://localhost"); } catch { url = null; }
    if (!url || url.pathname !== path) return; // not ours — leave it alone

    if (!password || url.searchParams.get("password") !== password) {
      socket.write("HTTP/1.1 401 Unauthorized\r\n\r\n");
      socket.destroy();
      return;
    }
    wss.handleUpgrade(req, socket, head, (ws) => wss.emit("connection", ws, req));
  });

  // One shared capture loop drives every connected viewer, so N viewers cost
  // the same as one. The loop only runs while someone is watching.
  let looping = false;
  let lastHash = null;
  let latestFrame = null; // most recent JPEG buffer, for the note-taking watcher

  // Send a JSON control/notes message to every connected viewer. Frames go as
  // binary; these go as text, so the page can tell them apart.
  function broadcastJSON(obj) {
    const text = JSON.stringify(obj);
    for (const ws of wss.clients) {
      if (ws.readyState === ws.OPEN) ws.send(text);
    }
  }

  function anyViewerReady() {
    for (const ws of wss.clients) {
      // bufferedAmount === 0 means that viewer has drained the last frame.
      if (ws.readyState === ws.OPEN && ws.bufferedAmount === 0) return true;
    }
    return false;
  }

  async function loop() {
    looping = true;
    const minFrameMs = Math.floor(1000 / targetFps);
    while (wss.clients.size > 0 && capture) {
      const started = Date.now();

      // Backpressure: if every viewer is still drawing the previous frame,
      // don't capture a new one — this is what keeps lag from snowballing.
      if (!anyViewerReady()) {
        await sleep(5);
        continue;
      }

      let frame;
      try {
        frame = await capture();
      } catch (err) {
        console.error("[screenshare] capture failed:", err.message);
        await sleep(500);
        continue;
      }
      if (!frame) { await sleep(500); continue; }

      // Skip identical frames (cheap length+sample hash) — a still desktop
      // sends almost nothing.
      const hash = frame.jpeg.length + ":" + frame.jpeg[(frame.jpeg.length / 2) | 0];
      latestFrame = frame.jpeg; // keep newest frame available to the watcher
      if (hash !== lastHash) {
        lastHash = hash;
        for (const ws of wss.clients) {
          if (ws.readyState === ws.OPEN && ws.bufferedAmount === 0) {
            ws.send(frame.jpeg, { binary: true });
          }
        }
      }

      const elapsed = Date.now() - started;
      if (elapsed < minFrameMs) await sleep(minFrameMs - elapsed);
    }
    looping = false;
  }

  wss.on("connection", (ws) => {
    console.log("[screenshare] viewer connected");
    if (!looping) loop();
    // Incoming text messages are control messages from the page (e.g. toggling
    // auto-notes). Binary is never expected from the viewer in view-only mode.
    ws.on("message", (data, isBinary) => {
      if (isBinary || !opts.onMessage) return;
      let msg;
      try { msg = JSON.parse(data.toString()); } catch { return; }
      try { opts.onMessage(msg, broadcastJSON); } catch (e) {
        console.error("[screenshare] onMessage error:", e.message);
      }
    });
    ws.on("close", () => console.log("[screenshare] viewer disconnected"));
    ws.on("error", () => {});
  });

  return {
    wss,
    broadcastJSON,
    getLatestFrame: () => latestFrame,
    hasViewers: () => wss.clients.size > 0,
  };
}

function sleep(ms) { return new Promise((r) => setTimeout(r, ms)); }

module.exports = { attachScreenShare };
