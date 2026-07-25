const pw = window.prompt("Password:") || "";
const storiesEl = document.getElementById("stories");
const bannerEl = document.getElementById("banner");
document.getElementById("dateline").textContent =
  new Date().toLocaleDateString(undefined, { weekday: "long", month: "long", day: "numeric", year: "numeric" });

const STAGE_LABEL = {
  proposed: "Proposed",
  passed_one_chamber: "Passed one chamber",
  finalized: "Finalized",
  effective: "In effect"
};
const RING_LABEL = { 1: "Your money", 2: "Minnesota / UMN", 3: "Wider" };

async function load() {
  try {
    const res = await fetch("/api/news?password=" + encodeURIComponent(pw));
    const data = await res.json();

    if (data.lastRun && data.lastRun.status === "source_failed") {
      bannerEl.textContent = "Some sources couldn't be reached this update: " + (data.lastRun.detail || "unknown");
    }

    if (!data.stories || data.stories.length === 0) {
      storiesEl.innerHTML = "<div class='loading'>No stories on the page right now.</div>";
      return;
    }

storiesEl.innerHTML = "";
    let leadUsed = false;
    let watchingHeaderShown = false;

    data.stories.forEach(s => {
      // Once we reach proposed stories, drop a divider — these are "watching," not news.
      if (s.stage === "proposed" && !watchingHeaderShown) {
        const div = document.createElement("div");
        div.className = "watching-divider";
        div.textContent = "Watching — introduced, not yet moved";
        storiesEl.appendChild(div);
        watchingHeaderShown = true;
      }
      const isLead = !leadUsed && s.ring === 1 && s.stage !== "proposed";
      if (isLead) leadUsed = true;
      storiesEl.appendChild(renderStory(s, isLead));
    });
  } catch (e) {
    storiesEl.innerHTML = "<div class='loading'>Couldn't load the page: " + e.message + "</div>";
  }
}

function renderStory(s, isLead) {
  const el = document.createElement("article");
  el.className = "story" + (isLead ? " lead" : "");

  const badges = [];
  if (s.stage) badges.push(`<span class="stage ${s.stage}">${STAGE_LABEL[s.stage] || s.stage}</span>`);
  if (s.ring) badges.push(`<span class="ring">${RING_LABEL[s.ring] || ""}</span>`);
  if (s.topic) badges.push(`<span class="topic-tag">${s.topic}</span>`);

  let contested = "";
  if (s.contested) {
    contested = `<div class="contested">
      <div class="claim">${escapeHtml(s.claim || "")}</div>
      <div class="counter">${escapeHtml(s.counter_claim || "")}</div>
    </div>`;
  }

  let corrob = "";
  if (Array.isArray(s.corroboration) && s.corroboration.length) {
    const links = s.corroboration.map(c => `<a href="${c.url}" target="_blank" rel="noopener">${escapeHtml(c.outlet)}</a>`).join(", ");
    corrob = `<div class="corrob">Corroborated: ${links}</div>`;
  }

  el.innerHTML = `
    <div class="badges">${badges.join("")}</div>
    <div class="headline">${escapeHtml(s.headline)}</div>
    <div class="summary">${escapeHtml(s.summary)}</div>
    ${s.consequence ? `<div class="consequence">${escapeHtml(s.consequence)}</div>` : ""}
    ${contested}
    <div class="source">Primary source:
      ${s.primary_source_url
        ? `<a href="${s.primary_source_url}" target="_blank" rel="noopener">${escapeHtml(s.primary_source_name || "source")}</a>`
        : escapeHtml(s.primary_source_name || "—")}
    </div>
    ${corrob}
  `;
  return el;
}

function escapeHtml(str) {
  return String(str || "").replace(/[&<>"']/g, c =>
    ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

load();