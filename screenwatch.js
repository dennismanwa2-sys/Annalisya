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
    effort = process.env.SCREEN_EFFORT || "low", // low|medium|high — higher = smarter, pricier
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
    recentNotes: [],      // for de-duplication (signatures of what we posted)
    memory: [],           // ephemeral session memory: things seen recently
                          // (graphs, tables, data) that help answer later parts.
                          // Lives only in RAM; cleared on disable/restart/Clear.
  };

  const MEMORY_MAX = 12; // keep the last N observations only

  function fingerprint(buf) {
    // Cheap change detector: length + a few sampled bytes.
    if (!buf || !buf.length) return "0";
    const n = buf.length;
    return `${n}:${buf[(n / 4) | 0]}:${buf[(n / 2) | 0]}:${buf[(3 * n / 4) | 0]}`;
  }

  // Normalize to a signature: lowercase, strip everything but letters/digits.
  // "Deadline: Oct 25" and "deadline oct 25" collapse to the same signature.
  function sig(s) {
    return String(s).toLowerCase().replace(/[^a-z0-9]+/g, "");
  }

  function isDuplicate(note) {
    const s = sig(note);
    if (!s) return true;
    return state.recentNotes.some((r) => {
      if (r === s) return true;
      // Containment only counts when the shorter one is substantial, so a
      // short note doesn't wrongly swallow every longer note that contains it.
      const shorter = s.length <= r.length ? s : r;
      const longer = s.length <= r.length ? r : s;
      return shorter.length >= 12 && longer.includes(shorter);
    });
  }

  function remember(note) {
    state.recentNotes.push(sig(note));
    if (state.recentNotes.length > 300) state.recentNotes.shift();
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
      "'note the important dates', the note is just the dates.\n" +
      "ANSWERING QUESTIONS:\n" +
      "- If the instruction asks you to answer a question that is on screen, " +
      "put the correct choice/answer in the 'answer' field (short: e.g. 'B' or " +
      "'B — Mitochondria'), and put a brief explanation of WHY it is correct in " +
      "'note'. Put a short identifier of the question itself (the stem, trimmed) " +
      "in the 'question' field so the same question is not answered twice. " +
      "If you are not answering a question, leave 'answer' and 'question' empty " +
      "and put what was asked in 'note'.\n" +
      "SESSION MEMORY (for multi-part questions):\n" +
      "- You may be shown 'Earlier this session' context below — things seen a " +
      "moment ago (a graph, a table, data) that are no longer on screen. You MAY " +
      "use that context to answer a question whose figure has scrolled off. " +
      "- In the 'memory' field, put a concise factual record of anything on " +
      "screen NOW that might be needed to answer a later part (describe a graph's " +
      "axes/trend/key values, a table's figures, given constants). Leave it empty " +
      "if there is nothing worth remembering. This is for your own later use, not " +
      "shown to the user.\n" +
      'FORMAT: Respond with ONLY a JSON object: ' +
      '{"relevant": boolean, "question": string, "answer": string, "note": string, "memory": string}. ' +
      "When relevant is false, 'question'/'answer'/'note' are empty (but you may " +
      "still fill 'memory'). No prose outside the JSON.";

    const content = [
      { type: "image", source: { type: "base64", media_type: "image/jpeg", data: jpeg.toString("base64") } },
    ];
    if (state.memory.length) {
      content.push({
        type: "text",
        text: "Earlier this session (context, not currently on screen):\n- " +
          state.memory.join("\n- "),
      });
    }
    content.push({ type: "text", text: "Standing instruction:\n" + state.instruction });

    const resp = await client.messages.create({
      model,
      max_tokens: 600,
      output_config: { effort }, // low by default; raise via SCREEN_EFFORT for harder work
      system,
      messages: [{ role: "user", content }],
    });

    const text = resp.content.filter((b) => b.type === "text").map((b) => b.text).join("");
    // Defensive parse — pull the first {...} even if the model adds stray text.
    const m = text.match(/\{[\s\S]*\}/);
    const empty = { relevant: false, question: "", answer: "", note: "", memory: "" };
    if (!m) return empty;
    try {
      const obj = JSON.parse(m[0]);
      return {
        relevant: !!obj.relevant,
        question: String(obj.question || ""),
        answer: String(obj.answer || ""),
        note: String(obj.note || ""),
        memory: String(obj.memory || ""),
      };
    } catch {
      return empty;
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
      const { relevant, question, answer, note, memory } = await analyze(frame);

      // Grow the ephemeral session memory from what was just seen.
      if (memory && memory.trim()) {
        const mem = memory.trim();
        if (!state.memory.some((x) => sig(x) === sig(mem))) {
          state.memory.push(mem);
          if (state.memory.length > MEMORY_MAX) state.memory.shift();
        }
      }

      const combined = (answer + " " + note).trim();
      // De-dup on the QUESTION when answering (stable across scrolling/re-reads);
      // otherwise de-dup on the note content.
      const dedupKey = question && question.trim() ? "q:" + question.trim() : combined;
      if (relevant && combined && !isDuplicate(dedupKey)) {
        remember(dedupKey);
        const payload = {
          type: "note",
          answer: answer.trim(),
          text: note.trim(),
          at: Date.now(),
        };
        if (broadcast) broadcast(payload);
        if (pushover) {
          const pushText = answer.trim()
            ? `Answer: ${answer.trim()}\n${note.trim()}`
            : note.trim();
          pushover.send("Anna saw something", pushText).catch((e) =>
            console.error("[screenwatch] pushover failed:", e.message)
          );
        }
        console.log("[screenwatch] note:", combined);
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

  // Wipe the ephemeral session memory and de-dup history — "done with this
  // session". Memory is RAM-only, so it also clears on restart automatically.
  function clearSession(broadcastJSON) {
    state.memory = [];
    state.recentNotes = [];
    if (broadcastJSON) broadcastJSON({ type: "session-cleared" });
  }

  // Called when the page toggles the feature or edits the instruction.
  function configure({ enabled, instruction }, broadcastJSON) {
    const wasEnabled = state.enabled;
    if (typeof enabled === "boolean") state.enabled = enabled;
    if (typeof instruction === "string") state.instruction = instruction;
    // Reset so a freshly-enabled watcher looks right away.
    if (state.enabled) { state.lastHash = null; state.lastAt = 0; }
    // Turning auto-notes OFF ends the session: forget what was seen.
    if (wasEnabled && !state.enabled) state.memory = [];
    const status = {
      type: "watch-status",
      enabled: state.enabled,
      instruction: state.instruction,
      ready: !!client,
    };
    if (broadcastJSON) broadcastJSON(status);
    return status;
  }

  return { configure, clearSession, state };
}

module.exports = { createWatcher };
