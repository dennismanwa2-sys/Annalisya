// screenwatch.js — live "read my screen and take notes" loop.
//
// When enabled, it periodically sends the latest screen frame to Claude along
// with YOUR standing instruction (e.g. "watch my email and note any important
// dates", or "if a practice question is on screen, write the question and the
// answer"). When Claude finds something relevant, the note is pushed to the
// /screen page and optionally to your phone via Pushover.
//
// Cost control is built in: it only looks when the screen has actually changed,
// never more often than WATCH_INTERVAL, and it skips notes that repeat a recent
// one. Each look is one AI vision call — see the model/cost note in the README.

const Anthropic = require("@anthropic-ai/sdk");

function createWatcher(opts = {}) {
  const {
    apiKey = process.env.ANTHROPIC_API_KEY,
    model = process.env.SCREEN_MODEL || "claude-opus-5-5",
    intervalMs = Number(process.env.SCREEN_WATCH_INTERVAL_MS) || 10000,
    getLatestFrame,          // () => Buffer|null   (from attachScreenShare)
    broadcast,               // (obj) => void       (pushes notes to the page)
    pushover,                // optional { send(title, message) }
  } = opts;

  if (!apiKey) {
    console.warn(
      "[screenwatch] ANTHROPIC_API_KEY is not set — auto-notes are disabled. " +
      "Add it to your .env to turn this on."
    );
  }

  const client = apiKey ? new Anthropic({ apiKey }) : null;

  // Mutable state the page controls via toggle messages.
  const state = {
    enabled: false,
    instruction: "",
    lastHash: null,       // frame fingerprint last analyzed
    lastAt: 0,            // when we last analyzed (ms)
    busy: false,          // a vision call is in flight
    recentNotes: [],      // for de-duplication
  };

  function fingerprint(buf) {
    // Cheap change detector: length + a few sampled bytes.
    if (!buf || !buf.length) return "0";
    const n = buf.length;
    return `${n}:${buf[(n / 4) | 0]}:${buf[(n / 2) | 0]}:${buf[(3 * n / 4) | 0]}`;
  }

  function isDuplicate(note) {
    const norm = note.trim().toLowerCase();
    return state.recentNotes.some(
      (r) => r === norm || r.includes(norm) || norm.includes(r)
    );
  }

  function remember(note) {
    state.recentNotes.push(note.trim().toLowerCase());
    if (state.recentNotes.length > 15) state.recentNotes.shift();
  }

  // Ask Claude to read the frame against the standing instruction and return
  // { relevant, note } as JSON.
  async function analyze(jpeg) {
    const system =
      "You watch a user's computer screen and take notes for them. " +
      "You are given ONE screenshot and a standing instruction describing what " +
      "to look for and what to write down.\n" +
      "RULES ABOUT WHAT YOU SEE:\n" +
      "- Only ever describe or quote things that are ACTUALLY visible in THIS " +
      "screenshot. Never invent, assume, or carry over screen contents you " +
      "cannot currently see. If it's not on screen, it did not happen.\n" +
      "- If nothing on screen matches the instruction right now, return not " +
      "relevant — do not force a note.\n" +
      "USING YOUR KNOWLEDGE:\n" +
      "- You MAY use your own knowledge to do what the instruction asks ABOUT " +
      "what is on screen — e.g. answer a question that is visible, or explain " +
      "something shown. The thing you act on must be on screen; the answer may " +
      "come from your knowledge. Keep answers accurate; if unsure, say so.\n" +
      "WRITE ONLY WHAT WAS ASKED:\n" +
      "- The 'note' must contain ONLY what the instruction told you to write — " +
      "nothing more. No preamble, no 'I see...', no description of the app or " +
      "context, no commentary, no extra observations. If the instruction says " +
      "'note the important dates', the note is just the dates. If it says " +
      "'write the question and the answer', the note is just those two things.\n" +
      'FORMAT: Respond with ONLY a JSON object: {"relevant": boolean, "note": string}. ' +
      "When relevant is true, 'note' is exactly and only what the instruction " +
      "asked you to write down. When false, 'note' is an empty string. " +
      "No prose outside the JSON.";

    const b64 = jpeg.toString("base64");
    const resp = await client.messages.create({
      model,
      max_tokens: 500,
      output_config: { effort: "low" }, // fast + cheap; this is screen-reading
      system,
      messages: [
        {
          role: "user",
          content: [
            { type: "image", source: { type: "base64", media_type: "image/jpeg", data: b64 } },
            { type: "text", text: "Standing instruction:\n" + state.instruction },
          ],
        },
      ],
    });

    const text = resp.content.filter((b) => b.type === "text").map((b) => b.text).join("");
    // Defensive parse — pull the first {...} even if the model adds stray text.
    const m = text.match(/\{[\s\S]*\}/);
    if (!m) return { relevant: false, note: "" };
    try {
      const obj = JSON.parse(m[0]);
      return { relevant: !!obj.relevant, note: String(obj.note || "") };
    } catch {
      return { relevant: false, note: "" };
    }
  }

  async function tick() {
    if (!state.enabled || !client || state.busy) return;
    if (!state.instruction.trim()) return;
    if (Date.now() - state.lastAt < intervalMs) return;

    const frame = getLatestFrame && getLatestFrame();
    if (!frame) return;

    const fp = fingerprint(frame);
    if (fp === state.lastHash) return; // screen hasn't changed since last look

    state.busy = true;
    state.lastAt = Date.now();
    state.lastHash = fp;
    try {
      const { relevant, note } = await analyze(frame);
      if (relevant && note.trim() && !isDuplicate(note)) {
        remember(note);
        const payload = { type: "note", text: note.trim(), at: Date.now() };
        if (broadcast) broadcast(payload);
        if (pushover) {
          pushover.send("Anna saw something", note.trim()).catch((e) =>
            console.error("[screenwatch] pushover failed:", e.message)
          );
        }
        console.log("[screenwatch] note:", note.trim());
      }
    } catch (err) {
      console.error("[screenwatch] analyze failed:", err.message);
      // Back off a little on errors so we don't hammer a failing API.
      state.lastAt = Date.now() + 5000;
    } finally {
      state.busy = false;
    }
  }

  const timer = setInterval(tick, 1500);
  if (timer.unref) timer.unref();

  // Called when the page toggles the feature or edits the instruction.
  function configure({ enabled, instruction }, broadcastJSON) {
    if (typeof enabled === "boolean") state.enabled = enabled;
    if (typeof instruction === "string") state.instruction = instruction;
    // Reset so a freshly-enabled watcher looks right away.
    if (state.enabled) { state.lastHash = null; state.lastAt = 0; }
    const status = {
      type: "watch-status",
      enabled: state.enabled,
      instruction: state.instruction,
      ready: !!client,
    };
    if (broadcastJSON) broadcastJSON(status);
    return status;
  }

  return { configure, state };
}

module.exports = { createWatcher };
