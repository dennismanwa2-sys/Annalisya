const writeTab = document.getElementById("write-tab");
const readTab = document.getElementById("read-tab");
const writeView = document.getElementById("write-view");
const readView = document.getElementById("read-view");

const bodyInput = document.getElementById("letter-body");
const photoInput = document.getElementById("photo-input");
const bgInput = document.getElementById("bg-input");
const sendBtn = document.getElementById("send-btn");
const statusEl = document.getElementById("compose-status");
const attachEl = document.getElementById("attachments");
const composeCard = document.getElementById("compose-card");
const swatchesEl = document.getElementById("swatches");
const listEl = document.getElementById("letters-list");

let appPassword = window.prompt("Password:") || "";
let selectedColor = null;

const COLORS = [
  "#e0719b", "#b5838d", "#6d6875", "#3d5a80",
  "#2a9d8f", "#e9c46a", "#f4a261", "#264653"
];

COLORS.forEach(c => {
  const s = document.createElement("div");
  s.className = "swatch";
  s.style.backgroundColor = c;
  s.addEventListener("click", () => {
    document.querySelectorAll(".swatch").forEach(x => x.classList.remove("selected"));
    s.classList.add("selected");
    selectedColor = c;
    composeCard.style.backgroundColor = c;
  });
  swatchesEl.appendChild(s);
});

function refreshAttachments() {
  const bits = [];
  if (photoInput.files[0]) bits.push("Photo: " + photoInput.files[0].name);
  if (bgInput.files[0]) bits.push("Background: " + bgInput.files[0].name);
  attachEl.textContent = bits.join("  •  ");
}

photoInput.addEventListener("change", refreshAttachments);

bgInput.addEventListener("change", () => {
  refreshAttachments();
  const f = bgInput.files[0];
  if (f) composeCard.style.backgroundImage = `url(${URL.createObjectURL(f)})`;
});

writeTab.addEventListener("click", () => {
  writeTab.classList.add("active");
  readTab.classList.remove("active");
  writeView.style.display = "block";
  readView.style.display = "none";
});

readTab.addEventListener("click", () => {
  readTab.classList.add("active");
  writeTab.classList.remove("active");
  writeView.style.display = "none";
  readView.style.display = "block";
  loadLetters();
});

sendBtn.addEventListener("click", async () => {
  const text = bodyInput.value.trim();
  if (!text) {
    statusEl.textContent = "Write something first.";
    return;
  }

  sendBtn.disabled = true;
  statusEl.textContent = "Sending...";

  const form = new FormData();
  form.append("password", appPassword);
  form.append("body", text);
  if (selectedColor) form.append("bg_color", selectedColor);
  if (photoInput.files[0]) form.append("image", photoInput.files[0]);
  if (bgInput.files[0]) form.append("bg_image", bgInput.files[0]);

  try {
    const res = await fetch("/api/letters", { method: "POST", body: form });

    const ct = res.headers.get("content-type") || "";
    if (!ct.includes("application/json")) {
      const raw = await res.text();
      console.error("Non-JSON response:", res.status, raw.slice(0, 500));
      statusEl.textContent = `Server returned ${res.status}, not JSON.`;
      sendBtn.disabled = false;
      return;
    }

    const data = await res.json();
    if (data.success) {
      statusEl.textContent = "Sent 💌";
      bodyInput.value = "";
      photoInput.value = "";
      bgInput.value = "";
      selectedColor = null;
      attachEl.textContent = "";
      composeCard.style.backgroundColor = "#1a1a1a";
      composeCard.style.backgroundImage = "none";
      document.querySelectorAll(".swatch").forEach(x => x.classList.remove("selected"));
    } else {
      statusEl.textContent = "Error: " + (data.error || "could not send");
    }
  } catch (err) {
    statusEl.textContent = "Error: " + err.message;
  }

  sendBtn.disabled = false;
});

async function loadLetters() {
  listEl.innerHTML = "<div class='empty'>Loading...</div>";
  try {
    const res = await fetch("/api/letters?password=" + encodeURIComponent(appPassword));
    const data = await res.json();

    if (!data.letters || data.letters.length === 0) {
      listEl.innerHTML = "<div class='empty'>No letters yet.</div>";
      return;
    }

    listEl.innerHTML = "";
    data.letters.forEach(letter => {
      const card = document.createElement("div");
      card.className = "letter-card";
      if (letter.bg_color) card.style.backgroundColor = letter.bg_color;
      if (letter.bg_image_url) card.style.backgroundImage = `url(${letter.bg_image_url})`;

      const inner = document.createElement("div");
      inner.className = "letter-inner";

      const date = document.createElement("div");
      date.className = "letter-date";
      date.textContent = new Date(letter.created_at).toLocaleString();

      const body = document.createElement("div");
      body.className = "letter-body";
      body.textContent = letter.body;

      inner.appendChild(date);
      inner.appendChild(body);

      if (letter.image_url) {
        const img = document.createElement("img");
        img.className = "letter-photo";
        img.src = letter.image_url;
        inner.appendChild(img);
      }

      card.appendChild(inner);
      listEl.appendChild(card);
    });
  } catch (err) {
    listEl.innerHTML = "<div class='empty'>Could not load letters: " + err.message + "</div>";
  }
}