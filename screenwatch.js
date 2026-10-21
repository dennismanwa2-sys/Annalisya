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
    getBrainText,            // optional () => string  (class reference notes)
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
      "MULTIPLE-CHOICE QUESTIONS:\n" +
      "- Whenever a multiple-choice question is on screen, ALWAYS fill 'choices' " +
      "as an array like [{\"label\":\"A\",\"text\":\"...\"}, ...] with every option " +
      "exactly as written, and put the correct option's label in 'correct' " +
      "(e.g. 'C') with a brief reason in 'note'. Do this even if the user only " +
      "asked for the question and choices — the correct answer stays hidden from " +
      "them until they pick one, it is only used to grade their choice.\n" +
      "ANSWERING QUESTIONS:\n" +
      "- If the instruction EXPLICITLY asks you to give/show the answer, also put " +
      "the correct choice/answer in the 'answer' field. If the user only asked to " +
      "write the question and its choices (NOT the answer), leave 'answer' EMPTY " +
      "(but still fill 'correct' and 'choices' as above). " +
      "Put a short identifier of the question (the stem, trimmed) in 'question' " +
      "so the same question is not posted twice. " +
      "For a non-question note, leave 'question'/'answer'/'choices'/'correct' " +
      "empty and put what was asked in 'note'.\n" +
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
      '{"relevant": boolean, "question": string, "choices": array, "correct": string, "answer": string, "note": string, "memory": string}. ' +
      "When relevant is false, the text fields are empty and 'choices' is [] " +
      "(you may still fill 'memory'). No prose outside the JSON.";

    // Class reference notes (the "brain"), if any — trusted knowledge to answer
    // accurately. Kept separate from the on-screen rule.
    const brain = getBrainText && getBrainText();
    const fullSystem = brain && brain.trim()
      ? system + "\n\nCLASS REFERENCE NOTES (trusted; use these to answer " +
        "accurately when relevant):\n" + brain.trim()
      : system;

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
      max_tokens: 1100, // room for a full question + all choices + explanation
      output_config: { effort }, // low by default; raise via SCREEN_EFFORT for harder work
      system: fullSystem,
      messages: [{ role: "user", content }],
    });

    const text = resp.content.filter((b) => b.type === "text").map((b) => b.text).join("");
    if (process.env.SCREEN_DEBUG) {
      console.log("\n[debug] model stop_reason:", resp.stop_reason);
      console.log("[debug] raw model output:\n" + text.slice(0, 1200) + "\n");
    }
    // Defensive parse — pull the first {...} even if the model adds stray text.
    const m = text.match(/\{[\s\S]*\}/);
    const empty = { relevant: false, question: "", choices: [], correct: "", answer: "", note: "", memory: "" };
    if (!m) return empty;
    try {
      const obj = JSON.parse(m[0]);
      // Normalize choices to [{label, text}] and drop anything malformed.
      let choices = Array.isArray(obj.choices) ? obj.choices : [];
      choices = choices
        .map((c) => ({ label: String(c && c.label || "").trim(), text: String(c && c.text || "").trim() }))
        .filter((c) => c.label && c.text);
      return {
        relevant: !!obj.relevant,
        question: String(obj.question || ""),
        choices,
        correct: String(obj.correct || "").trim(),
        answer: String(obj.answer || ""),
        note: String(obj.note || ""),
        memory: String(obj.memory || ""),
      };
    } catch {
      return empty;
    }
  }

  // Stage 2 — validity check. A multiple-choice item is only safe to render
  // (so clicking a choice works) when it has a question, at least two choices
  // with unique labels, and a correct label that is actually one of them.
  function validateMcq(q) {
    if (!q || !q.question || !q.question.trim()) return { ok: false, reason: "no question" };
    const choices = Array.isArray(q.choices) ? q.choices : [];
    if (choices.length < 2) return { ok: false, reason: "fewer than 2 choices" };
    const labels = choices.map((c) => String(c.label || "").trim().toUpperCase());
    if (labels.some((l) => !l)) return { ok: false, reason: "a choice has no label" };
    if (new Set(labels).size !== labels.length) return { ok: false, reason: "duplicate labels" };
    const correct = String(q.correct || "").trim().toUpperCase();
    if (!labels.includes(correct)) return { ok: false, reason: "correct not among choices" };
    return { ok: true };
  }

  // Stage 2 — a focused re-read used when the first pass gives an incomplete
  // or malformed question. It transcribes the question + every choice exactly,
  // then solves it using the brain. Returns a clean MCQ object.
  async function verifyMcq(jpeg) {
    const system =
      "You are shown a screenshot containing a multiple-choice question. Do two " +
      "jobs carefully:\n" +
      "1) TRANSCRIBE: copy the full question stem and EVERY answer choice exactly " +
      "as written, each with its letter/label (A, B, C, ...). Do not skip, " +
      "merge, summarize, or invent choices. Use only what is visible on screen " +
      "(plus the 'Earlier this session' context for figures that scrolled off).\n" +
      "2) SOLVE: determine the single correct choice and give a brief reason.\n" +
      'Respond with ONLY JSON: {"question": string, "choices": ' +
      '[{"label": string, "text": string}], "correct": string, "explanation": string}. ' +
      "If no clear multiple-choice question is fully visible, return " +
      '{"question":"","choices":[],"correct":"","explanation":""}. No prose outside JSON.';
    const brain = getBrainText && getBrainText();
    const full = brain && brain.trim()
      ? system + "\n\nCLASS REFERENCE NOTES (trusted; use to solve):\n" + brain.trim()
      : system;
    const content = [
      { type: "image", source: { type: "base64", media_type: "image/jpeg", data: jpeg.toString("base64") } },
    ];
    if (state.memory.length) {
      content.push({ type: "text", text: "Earlier this session:\n- " + state.memory.join("\n- ") });
    }
    content.push({ type: "text", text: "Transcribe and solve the multiple-choice question on screen." });

    const resp = await client.messages.create({
      model,
      max_tokens: 1400,
      output_config: { effort },
      system: full,
      messages: [{ role: "user", content }],
    });
    const text = resp.content.filter((b) => b.type === "text").map((b) => b.text).join("");
    if (process.env.SCREEN_DEBUG) console.log("[debug] verify raw:\n" + text.slice(0, 1200) + "\n");
    const m = text.match(/\{[\s\S]*\}/);
    if (!m) return { question: "", choices: [], correct: "", explanation: "" };
    try {
      const o = JSON.parse(m[0]);
      let choices = Array.isArray(o.choices) ? o.choices : [];
      choices = choices
        .map((c) => ({ label: String(c && c.label || "").trim(), text: String(c && c.text || "").trim() }))
        .filter((c) => c.label && c.text);
      return {
        question: String(o.question || ""),
        choices,
        correct: String(o.correct || "").trim(),
        explanation: String(o.explanation || ""),
      };
    } catch {
      return { question: "", choices: [], correct: "", explanation: "" };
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
      const { relevant, question, choices, correct, answer, note, memory } = await analyze(frame);

      // Grow the ephemeral session memory from what was just seen.
      if (memory && memory.trim()) {
        const mem = memory.trim();
        if (!state.memory.some((x) => sig(x) === sig(mem))) {
          state.memory.push(mem);
          if (state.memory.length > MEMORY_MAX) state.memory.shift();
        }
      }

      // Does this look like a multiple-choice question at all? (first pass had
      // choices, or the instruction is about questions/choices/answers)
      const looksLikeQuestion =
        choices.length >= 1 || /question|choice|answer|multiple/i.test(state.instruction);

      // Build a validated MCQ. Use the first pass if it's already well-formed
      // (and we're not forcing a double-check); otherwise run the verify pass.
      let mcq = null;
      const firstMcq = { question, choices, correct };
      const forceVerify = !!process.env.SCREEN_VERIFY;
      if (looksLikeQuestion) {
        if (!forceVerify && validateMcq(firstMcq).ok) {
          mcq = { question, choices, correct, explanation: note };
        } else {
          const v = await verifyMcq(frame);
          if (validateMcq(v).ok) mcq = { question: v.question, choices: v.choices, correct: v.correct, explanation: v.explanation };
          else if (validateMcq(firstMcq).ok) mcq = { question, choices, correct, explanation: note };
        }
      }

      const combined = (answer + " " + note + " " + question).trim();
      const qForKey = mcq ? mcq.question : question;
      // De-dup on the QUESTION when it's a question; otherwise on note content.
      const dedupKey = qForKey && qForKey.trim() ? "q:" + sig(qForKey) : combined;
      const hasContent = mcq || (answer + note).trim();
      if (process.env.SCREEN_DEBUG) {
        console.log("[debug] parsed:", {
          relevant, question: question.slice(0, 60), choices: choices.length,
          correct, answerSet: !!answer.trim(), mcqValid: !!mcq,
          willPost: !!(relevant && hasContent && !isDuplicate(dedupKey)),
          duplicate: isDuplicate(dedupKey),
        });
      }
      if (relevant && hasContent && !isDuplicate(dedupKey)) {
        remember(dedupKey);
        let payload;
        if (mcq) {
          payload = {
            type: "mcq",
            question: mcq.question.trim(),
            choices: mcq.choices,   // [{label, text}]
            correct: mcq.correct,   // hidden on the page until the user picks
            explanation: (mcq.explanation || "").trim(),
            revealed: !!answer.trim(), // true if the user asked to be shown the answer
            at: Date.now(),
          };
        } else {
          payload = { type: "note", answer: answer.trim(), text: note.trim(), at: Date.now() };
        }
        if (broadcast) broadcast(payload);
        if (pushover) {
          const pushText = mcq
            ? (answer.trim() ? `Answer: ${mcq.correct}\n${(mcq.explanation || "").trim()}` : `Question posted: ${mcq.question.trim()}`)
            : (answer.trim() ? `Answer: ${answer.trim()}\n${note.trim()}` : note.trim());
          pushover.send("Anna saw something", pushText).catch((e) =>
            console.error("[screenwatch] pushover failed:", e.message)
          );
        }
        console.log("[screenwatch]", mcq ? "mcq:" : "note:", (qForKey || combined).slice(0, 80));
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
