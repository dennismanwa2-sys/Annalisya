// === Annalisya render worker — runs on Dennis's laptop, separate from server.js ===
require("dotenv").config();
const { createClient } = require("@supabase/supabase-js");
const { spawn } = require("child_process");
const fs = require("fs");

const { google } = require("googleapis");

const oauth2Client = new google.auth.OAuth2(
  process.env.GOOGLE_CLIENT_ID,
  process.env.GOOGLE_CLIENT_SECRET,
  process.env.GOOGLE_REDIRECT_URI
);

async function loadGoogleToken() {
  const { data } = await supabase.from("google_tokens").select("token").eq("id", 1).single();
  if (data && data.token) {
    oauth2Client.setCredentials(data.token);
    console.log("Worker loaded Google token.");
  } else {
    console.log("Worker: no Google token found — uploads will fail until /authorize is done.");
  }
}

const supabase = createClient(process.env.SUPABASE_URL, process.env.SUPABASE_SERVICE_KEY);
const FFMPEG = process.env.FFMPEG_PATH || "ffmpeg";
const FONT = "C\\:/Windows/Fonts/arial.ttf";
const POLL_MS = 5000;

// === Turn WORD-level transcript into timed caption chunks ===
function buildCaptionFilters(words, opts = {}) {
  const {
    maxWords = 5,           // words per caption chunk
    maxChars = 38,          // or break sooner if the line gets long
    gapBreakS = 1.0,        // start a new caption if the pause exceeds this
    minDurationS = 0.8,     // hold each caption at least this long
    fontPath = "C\\:/Windows/Fonts/arial.ttf",
    yPos = 1500
  } = opts;

  if (!words || words.length === 0) return { filters: "", chunks: [] };

  const chunks = [];
  let cur = null;

  for (const w of words) {
    const text = (w.text || w.word || "").trim();
    if (!text) continue;

    const gap = cur ? w.start - cur.end : 0;
    const wouldBeTooLong = cur && (cur.words.length >= maxWords || (cur.text + " " + text).length > maxChars);
    const bigGap = cur && gap > gapBreakS;

    if (!cur || wouldBeTooLong || bigGap) {
      if (cur) chunks.push(cur);
      cur = { start: w.start, end: w.end, text, words: [text] };
    } else {
      cur.text += " " + text;
      cur.end = w.end;
      cur.words.push(text);
    }
  }
  if (cur) chunks.push(cur);

  for (const c of chunks) {
    if (c.end - c.start < minDurationS) c.end = c.start + minDurationS;
  }

  const esc = (s) => s
    .replace(/\\/g, "\\\\")
    .replace(/'/g, "\u2019")
    .replace(/:/g, "\\:")
    .replace(/%/g, "\\%");

  const filters = chunks.map(c =>
    `drawtext=fontfile='${fontPath}':text='${esc(c.text)}':` +
    `fontcolor=white:fontsize=52:borderw=3:bordercolor=black:` +
    `x=(w-text_w)/2:y=${yPos}:enable='between(t,${c.start.toFixed(2)},${c.end.toFixed(2)})'`
  ).join(",");

  return { filters, chunks };
}

async function renderJob(job) {
  console.log(`\n--- Rendering job ${job.id} (case ${job.case_number}) ---`);

  if (!job.video_path || !fs.existsSync(job.video_path)) {
    return { ok: false, reason: `video_path missing or not on disk: ${job.video_path}` };
  }

  const outPath = `./renders/${job.case_number || "job"}-${job.id.slice(0, 8)}.mp4`;
  if (!fs.existsSync("./renders")) fs.mkdirSync("./renders");

  // Build caption filters from the job's real transcript.
  let captionChain = "";
  const words = job.transcript?.timeline || job.transcript?.words || [];
  if (words.length > 0) {
    const { filters, chunks } = buildCaptionFilters(words);
    captionChain = filters;
    console.log(`  Built ${chunks.length} caption chunks from transcript.`);
  } else {
    console.log("  No word-level transcript on job — rendering without captions.");
  }

  // Vertical transform, then captions (if any) chained on.
  const vf =
    `[0:v]scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920,boxblur=40:5[bg];` +
    `[0:v]scale=1080:-1[fg];` +
    `[bg][fg]overlay=(W-w)/2:(H-h)/2` +
    (captionChain ? `[ov];[ov]${captionChain}[vout]` : `[vout]`);

  const args = ["-y", "-i", job.video_path, "-filter_complex", vf, "-map", "[vout]", "-map", "0:a?", outPath];

  const result = await runFfmpeg(args);
  if (!result.ok) {
    console.log("  ffmpeg failed:", result.reason, result.stderr || "");
    return { ok: false, reason: result.reason };
  }

  const mb = (fs.statSync(outPath).size / 1024 / 1024).toFixed(1);
  console.log(`  Rendered -> ${outPath} (${mb} MB)`);
  return { ok: true, outPath };
}

async function claimAndRender() {
  // Find one job ready to render
  const { data: jobs, error } = await supabase
    .from("video_jobs")
    .select("*")
    .eq("status", "ready_to_render")
    .order("created_at", { ascending: true })
    .limit(1);

  if (error) { console.log("Poll error:", error.message); return; }
  if (!jobs || jobs.length === 0) return; // nothing to do

  const job = jobs[0];

  // Claim it so a second worker (or a re-poll) doesn't grab it too
  const { data: claimed } = await supabase
    .from("video_jobs")
    .update({ status: "rendering", updated_at: new Date().toISOString() })
    .eq("id", job.id)
    .eq("status", "ready_to_render")
    .select();

  if (!claimed || claimed.length === 0) return; // someone else claimed it first

  const result = await renderJob(job);

  await supabase.from("video_jobs").update({
status: result.ok ? "awaiting_approval" : "ready_to_render",
    output_path: result.ok ? result.outPath : null,
    notes: result.ok ? job.notes : `RENDER FAILED: ${result.reason}`,
    updated_at: new Date().toISOString()
  }).eq("id", job.id);

  console.log(result.ok ? `  Job ${job.id} marked rendered.` : `  Job ${job.id} returned to queue after failure.`);
}

async function uploadToYouTube(job) {
  const filePath = job.output_path;
  if (!filePath || !fs.existsSync(filePath)) {
    return { ok: false, reason: `output file missing: ${filePath}` };
  }

  const title = (job.notes_title || `Case ${job.case_number || "footage"}`).slice(0, 95) + " #Shorts";
  const description = job.notes_description ||
    `Body-worn camera footage. Case ${job.case_number || ""}. Narration is AI-generated.`;

  const youtube = google.youtube({ version: "v3", auth: oauth2Client });

  try {
    const res = await youtube.videos.insert({
      part: ["snippet", "status"],
      requestBody: {
        snippet: {
          title,
          description,
          tags: ["bodycam", "police", "shorts"],
          categoryId: "25"   // News & Politics
        },
        status: {
          privacyStatus: "private",              // ALWAYS private — you publish in Studio
          selfDeclaredMadeForKids: false,
          containsSyntheticMedia: true           // AI voiceover disclosure — required
        }
      },
      media: {
        body: fs.createReadStream(filePath)
      }
    });

    const videoId = res.data.id;
    console.log(`  Uploaded to YouTube (PRIVATE): https://studio.youtube.com/video/${videoId}/edit`);
    return { ok: true, videoId };
  } catch (e) {
    const detail = e.errors ? JSON.stringify(e.errors) : e.message;
    console.log("  YouTube upload failed:", detail);
    return { ok: false, reason: detail };
  }
}

async function claimAndUpload() {
  const { data: jobs } = await supabase
    .from("video_jobs")
    .select("*")
    .eq("status", "approved")
    .order("updated_at", { ascending: true })
    .limit(1);

  if (!jobs || jobs.length === 0) return;
  const job = jobs[0];

  // Claim it atomically
  const { data: claimed } = await supabase
    .from("video_jobs")
    .update({ status: "uploading", updated_at: new Date().toISOString() })
    .eq("id", job.id)
    .eq("status", "approved")
    .select();

  if (!claimed || claimed.length === 0) return;

  console.log(`\n--- Uploading job ${job.id} (case ${job.case_number}) ---`);
  const result = await uploadToYouTube(job);

  await supabase.from("video_jobs").update({
    status: result.ok ? "uploaded" : "approved",
    notes: result.ok
      ? `Uploaded PRIVATE to YouTube: ${result.videoId} — publish in Studio`
      : `UPLOAD FAILED: ${result.reason}`,
    updated_at: new Date().toISOString()
  }).eq("id", job.id);

  console.log(result.ok ? `  Job ${job.id} uploaded.` : `  Job returned to approved after failure.`);
}

console.log("Render worker started. Polling every", POLL_MS / 1000, "seconds. Ctrl+C to stop.");
loadGoogleToken();
setInterval(() => { claimAndRender(); claimAndUpload(); }, POLL_MS);

if (process.argv.includes("--test-job")) {
  const jobId = process.argv[process.argv.indexOf("--test-job") + 1];
  supabase.from("video_jobs").select("*").eq("id", jobId).single().then(({ data: job }) => {
    if (!job) { console.log("No job found."); process.exit(1); }
    const words = job.transcript?.timeline || job.transcript?.words || [];
    console.log(`Job ${jobId}: ${words.length} words in transcript.`);
    if (words.length) {
      const { chunks } = buildCaptionFilters(words);
      console.log(`${chunks.length} caption chunks:`);
      chunks.slice(0, 8).forEach((c, i) => console.log(`  ${i+1}. [${c.start.toFixed(1)}s] "${c.text}"`));
    }
    process.exit(0);
  });
}

if (process.argv.includes("--captions")) {
  const sample = [
    {text:"How",start:127.90,end:128.28},{text:"you",start:128.28,end:128.66},{text:"doing",start:128.66,end:128.90},
    {text:"man",start:135.04,end:135.30},{text:"Do",start:135.30,end:135.46},{text:"you",start:135.46,end:135.46},
    {text:"have",start:135.46,end:135.58},{text:"ID",start:135.58,end:135.88},{text:"No",start:136.54,end:136.82},
    {text:"Are",start:137.22,end:137.40},{text:"you",start:137.40,end:137.48},{text:"over",start:137.48,end:137.82},
    {text:"18",start:137.82,end:138.12},{text:"I\u2019m",start:138.40,end:138.62},{text:"18",start:138.62,end:139.04}
  ];

  const { filters, chunks } = buildCaptionFilters(sample);

  console.log("\n=== Caption chunks ===");
  chunks.forEach((c, i) =>
    console.log(`${i + 1}. [${c.start.toFixed(2)}s\u2013${c.end.toFixed(2)}s] "${c.text}"`));

  console.log("\n=== drawtext filter string ===\n");
  console.log(filters);
  console.log("\n(No video rendered.)");
  process.exit(0);
}