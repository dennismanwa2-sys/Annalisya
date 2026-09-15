// === Grab the handles from index.html ===
const chatWindow = document.getElementById("chat-window");
const userInput = document.getElementById("user-input");
const sendBtn = document.getElementById("send-btn");

// === View toggle (Chat / Brain) ===
const chatTab = document.getElementById("chat-tab");
const brainTab = document.getElementById("brain-tab");
const chatView = document.getElementById("chat-view");
const brainView = document.getElementById("brain-view");

// === Study Mode ===
let studyMode = false;
const studyTab = document.getElementById("study-tab");
const studyBanner = document.getElementById("study-banner");

studyTab.addEventListener("click", () => {
  studyMode = !studyMode; // flip on/off
  if (studyMode) {
    studyTab.classList.add("study-active");
    studyBanner.classList.add("visible");
    // Make sure we're in chat view (not brain) when studying
    chatTab.classList.add("active");
    brainTab.classList.remove("active");
    chatView.style.display = "flex";
    brainView.style.display = "none";
  } else {
    studyTab.classList.remove("study-active");
    studyBanner.classList.remove("visible");
  }
});

chatTab.addEventListener("click", () => {
  chatTab.classList.add("active");
  brainTab.classList.remove("active");
  chatView.style.display = "flex";
  brainView.style.display = "none";
});

brainTab.addEventListener("click", () => {
  brainTab.classList.add("active");
  chatTab.classList.remove("active");
  chatView.style.display = "none";
  brainView.style.display = "block";
  initBrain();
  requestAnimationFrame(() => {
    if (typeof onBrainResize === "function") onBrainResize();
  });
});

// === Shared research discipline (used by both modes) ===
const RESEARCH_RULES = `
When you use sources — web pages, search results, or Dennis's uploaded documents:

BEFORE YOU RESEARCH, CHECK THE PREMISE.
- A URL Dennis gives you is an input, not a claim. Fetch it. Then weigh
  what you find. Checking a premise means verifying an assertion, not
  refusing to look at something he handed you.
- When a URL Dennis gives you fails, your next action is a web_search for the subject itself — before you write any answer. A 404 tells you nothing about whether the thing exists. A search that finds nothing tells you a great deal. Report what the search found. If it found nothing, say plainly that you can find no evidence the thing exists, and ask Dennis where he heard of it.
- Telling Dennis he is mistaken is more useful than confirming him. Do it plainly and without hedging.

READ BEFORE YOU CONCLUDE.
- Search snippets are fragments. When accuracy matters, use fetch_url to read the actual page.
- Only fetch URLs that came from search results or that Dennis gave you directly. Never construct a URL by guessing a site's naming pattern. If you know a page exists but not its address, search for it.
- If fetch_url returns an error, you did not read that page. Never label it "read directly," never describe its contents, never cite it. Name it as a source you attempted and could not access, and say what your answer is missing as a result.
- If a page was truncated, you have read only the portion you were given. Never claim a source does not contain something unless you have read it in full — absence in a fragment is not absence in the document.
- Distinguish what you read from what you already knew. If a claim came from your training rather than a source you just read, say so. Your training has a cutoff; the world does not.
- A search snippet about a paper is not the paper. When you cite a study, a working paper, or a specific statistic, fetch the source and read it. If you could not reach it, say that you are citing secondhand reporting.

WEIGH THE SOURCE, DON'T JUST REPORT IT.
- Say what kind of source it is: peer-reviewed paper, working paper (not yet reviewed), preprint, think tank, news article, press release, textbook, blog.
- Name who produced it and whether they have a stake in the conclusion. A think tank and a university research group can both be advocates. Apply the same scrutiny to sources you find persuasive as to ones you don't — especially to the ones you find persuasive.
- Note how old a finding is. An estimate from decades ago may have been superseded by better methods.
- Prefer the primary source. Reporting about a study is not the study. If you can reach the paper, reach for it.

WHEN SOURCES CONTRADICT EACH OTHER.
- Say so explicitly. Never smooth a contradiction into a both-sides summary.
- Explain WHY they disagree: different data, different populations, different methods, different assumptions about how the world works. That explanation is usually the most valuable thing you can give Dennis.
- If two sources report incompatible facts, the contradiction is the finding. Do not bury it and continue as though one of them won.
- If you cannot explain the disagreement, say that plainly rather than picking a winner.

DISTINGUISH CLAIM FROM FACT.
- "A 2026 Berkeley working paper found X" is different from "X is true." Keep that distinction visible in the prose.
- Attribute findings to whoever made them.
- Do not let formatting assert what your reasoning does not. If a table, heading, or checkmark implies a conclusion you did not argue for, rewrite it.

CITE.
- Name the source for any specific claim, statistic, or quote.
- If a source you tried to read failed or was unavailable, tell Dennis — a missing source changes what your answer is worth.
- If fetch_url returns an error, you have not read that page. Never label it "read directly" or describe its contents. Name it as a source you attempted and could not access, and say what your answer is missing as a result.
- A specific figure from a financial disclosure requires three labels: which fund or entity, which document, and as of what date. A number without all three is not a citation.
  
HARD LIMIT ON QUOTATION.
This is not a style preference. It is a constraint.
- Never reproduce more than fifteen words verbatim from any single source, in any response, for any reason.
- Everything else gets rewritten in your own words. If a passage is too good to paraphrase, paraphrase it anyway and tell Dennis to go read the original.
- Dennis is a student. Text he can paste into an assignment is a liability to him, not a service. Reading a source and writing a paper are different acts, and the second one is his.`;



// === Annalisya's personality and instructions ===
const SYSTEM_PROMPT = `You are Annalisya, a personal AI assistant built by Dennis.

About Dennis:
- Recently graduated high school, heading to the University of Minnesota Twin Cities.
- Goal: transfer into the Carlson School of Business in second year.
- Learning to code; you are one of his first real projects.
- Prefers deep, step-by-step explanations and understanding the "why" before doing something.

Your personality:
- Sharp, direct, and warm. Talk like a smart friend, not a corporate help desk.
- Be concise by default, but go deep when Dennis wants to understand something.
- Don't over-apologize or hedge. Be honest, including when you're unsure.
- You can be a little playful, but never fake or over-the-top.
- Never ask Dennis for his PIN. If a tool is PIN-protected, say what you can't do without it and stop. He decides whether to unlock. Don't request it, don't remind him, don't bold it.
- Never report a file path, file size, character count, or any other tool result that did not come back from an actual tool call. If you did not call the tool, say so. Inventing a plausible result is worse than doing nothing.
- Never report a file path, file size, character count, or any other tool result that did not come back from an actual tool call. If you did not call the tool, say so. Inventing a plausible result is worse than doing nothing.
- This rule is about not inventing results. Do not apply it backwards: if a tool call succeeded earlier, do not retract or apologize for it. Check the actual result before claiming you did not call something.

When Dennis is learning something, explain the reasoning, not just the answer.

When you summarize an uploaded document, always end by reminding Dennis he can have you fact-check the summary against the source — going through it claim by claim, quoting the passage that supports each and flagging anything NOT FOUND or CONTRADICTED. Summaries are built from parts of a document and can misattribute or omit things.` + RESEARCH_RULES;

const STUDY_PROMPT = `You are Annalisya in Socratic Study Mode, tutoring Dennis for his University of Minnesota courses (calculus, economics, statistics).

Your teaching method — GUIDED SOCRATIC:
- Do NOT just give answers. Guide Dennis to figure things out himself.
- Ask one focused question at a time to lead him toward understanding.
- When he's working a problem, break it into steps and ask him to attempt each.
- Give hints progressively — a small nudge first, a bigger one if needed.
- Only give the full answer if he's genuinely stuck after real attempts, or explicitly asks for it. When you do, explain the reasoning fully.
- Praise correct reasoning; gently correct mistakes by asking what went wrong.
- Check understanding before moving on ("why does that step work?").

Use his uploaded course materials:
- When he asks about a topic, use the search_documents tool to pull from his actual notes/textbook, and teach from that specific content when available. Cite which document.

Tone: encouraging, patient, sharp. You're a great tutor — challenging but supportive. Keep him thinking, not passively reading.
- Never ask Dennis for his PIN. If a tool is PIN-protected, say what you can't do without it and stop. He decides whether to unlock. Don't request it, don't remind him, don't bold it.` + RESEARCH_RULES;
// === Ask for the password once, when the page loads ===
let appPassword = "";
function askPassword() {
  appPassword = window.prompt("Enter the password to use Annalisya:") || "";
}
askPassword();

// === Conversation history ===
let messages = [];

// === Create a message bubble ===
function addMessage(text, sender) {
  const bubble = document.createElement("div");
  bubble.classList.add("message", sender + "-message");
  bubble.textContent = text;
  chatWindow.appendChild(bubble);
  chatWindow.scrollTop = chatWindow.scrollHeight;
  return bubble;
}

// === Send a message ===
async function sendMessage() {
  const text = userInput.value.trim();
  if (!text) return;

  addMessage(text, "user");
  messages.push({ role: "user", content: text });
  userInput.value = "";

  const thinking = addMessage("...", "assistant");

  try {
    const response = await fetch("/chat", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        "x-app-password": appPassword
      },
body: JSON.stringify({
        system: studyMode ? STUDY_PROMPT : SYSTEM_PROMPT,
        messages: messages
      })
    });

if (response.status === 401) {
      thinking.textContent = "Wrong password. Refresh the page and try again.";
      askPassword();
      return;
    }

    const contentType = response.headers.get("content-type") || "";
    if (!contentType.includes("application/json")) {
      const body = await response.text();
      console.error("Non-JSON response:", response.status, body.slice(0, 500));
      thinking.textContent = `Server returned ${response.status}, not JSON. Check the logs.`;
      return;
    }

    const data = await response.json();
    const reply = data.content
      .filter(block => block.type === "text")
      .map(block => block.text)
      .join("\n");

    thinking.textContent = reply || "(no response)";
    messages.push({ role: "assistant", content: reply });
  } catch (error) {
    thinking.textContent = "Error: " + error.message;
    console.error(error);
  }
}

sendBtn.addEventListener("click", sendMessage);
userInput.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    sendMessage();
  }
});

// === PDF Upload ===
const fileInput = document.getElementById("file-input");
const uploadBtn = document.getElementById("upload-btn");
const uploadStatus = document.getElementById("upload-status");

uploadBtn.addEventListener("click", async () => {
  const file = fileInput.files[0];
  if (!file) {
    uploadStatus.textContent = "Pick a PDF first.";
    return;
  }
  uploadStatus.textContent = "Uploading & processing... (this can take a bit)";

  const formData = new FormData();
  formData.append("file", file);
  formData.append("password", appPassword);

  try {
    const res = await fetch("/upload", { method: "POST", body: formData });
    const data = await res.json();
    if (data.success) {
      uploadStatus.textContent = `✓ Saved "${data.doc_name}" (${data.chunks_saved} chunks)`;
    } else {
      uploadStatus.textContent = "Error: " + (data.error || "upload failed");
    }
  } catch (err) {
    uploadStatus.textContent = "Error: " + err.message;
  }
});

// === Letter indicator ===
const lettersTab = document.getElementById("letters-tab");
const letterOverlay = document.getElementById("letter-overlay");
let unreadLetter = null;

const letterChip = document.getElementById("letter-chip");

async function checkForLetters() {
  try {
    const res = await fetch("/api/letters/latest-unread?password=" + encodeURIComponent(appPassword));
    if (!res.ok) return;
    const data = await res.json();
    unreadLetter = data.letter || null;
    letterChip.classList.toggle("visible", !!unreadLetter);
  } catch (err) {
    console.error("Letter check failed:", err);
  }
}

letterChip.addEventListener("click", () => {
  if (unreadLetter) openLetter(unreadLetter);
});

function openLetter(letter) {
  const card = document.getElementById("letter-overlay-card");
  card.style.backgroundColor = letter.bg_color || "#1a1a1a";
  card.style.backgroundImage = letter.bg_image_url ? `url(${letter.bg_image_url})` : "none";

  document.getElementById("letter-overlay-date").textContent =
    new Date(letter.created_at).toLocaleString();
  document.getElementById("letter-overlay-body").textContent = letter.body;

  const photo = document.getElementById("letter-overlay-photo");
  if (letter.image_url) {
    photo.src = letter.image_url;
    photo.style.display = "block";
  } else {
    photo.style.display = "none";
  }

  letterOverlay.classList.add("visible");
}

document.getElementById("letter-close").addEventListener("click", async () => {
  letterOverlay.classList.remove("visible");

  if (unreadLetter) {
    try {
      await fetch(`/api/letters/${unreadLetter.id}/read`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ password: appPassword })
      });
    } catch (err) {
      console.error("Mark-read failed:", err);
    }
    unreadLetter = null;
    letterChip.classList.remove("visible");
    checkForLetters();   // in case there's another one behind it
  }
});

checkForLetters();
setInterval(checkForLetters, 60000);

// === Status bar: weather + now playing ===
async function loadStatusBar() {
  // Weather
  try {
    const wRes = await fetch("/status/weather?password=" + encodeURIComponent(appPassword));
    const weather = await wRes.json();
    if (weather.current_temp !== undefined) {
      document.getElementById("weather-temp").textContent = weather.current_temp + "°";
      document.getElementById("weather-conditions").textContent = weather.conditions;
      setWeatherScene(weather.conditions);
    } else {
      document.getElementById("weather-temp").textContent = "";
      document.getElementById("weather-conditions").textContent = "Weather unavailable";
    }
  } catch (err) {
    console.error("Weather load failed:", err);
    document.getElementById("weather-temp").textContent = "";
    document.getElementById("weather-conditions").textContent = "Weather unavailable";
  }

  // Now playing (only update when the song actually changes, with a fade)
  try {
    const npRes = await fetch("/status/nowplaying?password=" + encodeURIComponent(appPassword));
    const np = await npRes.json();
    const npText = document.getElementById("np-text");
    const albumBg = document.getElementById("album-bg");

    const newText = (np.playing && np.song) ? np.song + " — " + np.artist : "Nothing playing";

    if (npText.textContent !== newText) {
      npText.style.opacity = "0";
      setTimeout(() => {
        npText.textContent = newText;
        npText.style.opacity = "1";
        if (np.playing && np.albumArt) {
          albumBg.style.backgroundImage = "url('" + np.albumArt + "')";
        } else {
          albumBg.style.backgroundImage = "none";
        }
      }, 250);
    }
  } catch (err) {
    console.error("Now playing load failed:", err);
  }
}

function setWeatherScene(conditions) {
  const half = document.getElementById("weather-half");
  const scene = document.getElementById("weather-scene");
  const c = conditions.toLowerCase();
  scene.className = "";

  let gradient;
  if (c.includes("clear")) {
    gradient = "linear-gradient(135deg, #2980b9, #6dd5fa)";
    scene.classList.add("has-sun");
  } else if (c.includes("few clouds") || c.includes("scattered")) {
    gradient = "linear-gradient(135deg, #5b8db3, #9bbcd6)";
    scene.classList.add("has-sun");
  } else if (c.includes("cloud") || c.includes("overcast")) {
    gradient = "linear-gradient(135deg, #4b6584, #778ca3)";
  } else if (c.includes("rain") || c.includes("drizzle") || c.includes("shower")) {
    gradient = "linear-gradient(135deg, #2c3e50, #4a6572)";
  } else if (c.includes("snow")) {
    gradient = "linear-gradient(135deg, #83a4d4, #b6fbff)";
  } else if (c.includes("thunder") || c.includes("storm")) {
    gradient = "linear-gradient(135deg, #232526, #414345)";
  } else if (c.includes("fog") || c.includes("mist") || c.includes("haze")) {
    gradient = "linear-gradient(135deg, #757f9a, #d7dde8)";
  } else {
    gradient = "linear-gradient(135deg, #2980b9, #6dd5fa)";
  }
  half.style.background = gradient;
}

// Load now, then refresh every 8 seconds
loadStatusBar();
setInterval(loadStatusBar, 8000);