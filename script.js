// === Grab the handles from index.html ===
const chatWindow = document.getElementById("chat-window");
const userInput = document.getElementById("user-input");
const sendBtn = document.getElementById("send-btn");

// === View toggle (Chat / Brain) ===
const chatTab = document.getElementById("chat-tab");
const brainTab = document.getElementById("brain-tab");
const chatView = document.getElementById("chat-view");
const brainView = document.getElementById("brain-view");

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
});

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

When Dennis is learning something, explain the reasoning, not just the answer.`;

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
      body: JSON.stringify({ system: SYSTEM_PROMPT, messages: messages })
    });

    if (response.status === 401) {
      thinking.textContent = "Wrong password. Refresh the page and try again.";
      askPassword();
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