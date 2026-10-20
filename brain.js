// brain.js — loads your class reference notes (the "brain") from a folder and
// hands the text to the screen watcher so it can answer accurately.
//
// Put plain-text (.txt / .md) or PDF (.pdf) files in a `brain/` folder next to
// the server. On startup everything is read, concatenated, and capped at a
// token budget (big notes should be distilled study notes, not whole
// textbooks). If the folder is missing or empty, the brain is simply empty and
// answering falls back to the model's general knowledge.

const fs = require("fs");
const path = require("path");

let pdfParse = null;
try { pdfParse = require("pdf-parse"); } catch { /* PDFs skipped if unavailable */ }

async function readFileText(file) {
  const ext = path.extname(file).toLowerCase();
  if (ext === ".txt" || ext === ".md") {
    return fs.readFileSync(file, "utf8");
  }
  if (ext === ".pdf" && pdfParse) {
    try {
      const data = await pdfParse(fs.readFileSync(file));
      return data.text || "";
    } catch (e) {
      console.error(`[brain] could not read PDF ${path.basename(file)}: ${e.message}`);
      return "";
    }
  }
  return ""; // unsupported type
}

function listFiles(dir) {
  const out = [];
  let entries;
  try { entries = fs.readdirSync(dir, { withFileTypes: true }); } catch { return out; }
  for (const e of entries) {
    const full = path.join(dir, e.name);
    if (e.isDirectory()) out.push(...listFiles(full));
    else out.push(full);
  }
  return out;
}

function createBrain(opts = {}) {
  const dir = opts.dir || path.join(__dirname, "brain");
  // ~4 chars per token; 32000 chars ≈ 8000 tokens of reference per answer.
  const maxChars = opts.maxChars || 32000;
  let text = "";

  async function reload() {
    const files = listFiles(dir).filter((f) =>
      [".txt", ".md", ".pdf"].includes(path.extname(f).toLowerCase())
    );
    const parts = [];
    for (const f of files) {
      const t = (await readFileText(f)).trim();
      if (t) parts.push(`# ${path.basename(f)}\n${t}`);
    }
    text = parts.join("\n\n");
    if (text.length > maxChars) text = text.slice(0, maxChars);
    return { files: files.length, chars: text.length };
  }

  return {
    reload,
    getText: () => text,
    get length() { return text.length; },
  };
}

module.exports = { createBrain };
