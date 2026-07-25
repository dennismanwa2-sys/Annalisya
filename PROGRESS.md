# Annalisya — Progress

Personal AI assistant. Live at https://annalisya.onrender.com
Repo: github.com/dennismanwa2-sys/Annalisya (private)
Local: C:\Users\denni\Dev\Annalysia  (moved out of OneDrive — do not move back)

---

## Stack

- Node.js / Express (`server.js`), static front-end (`index.html`, `script.js`, `styles.css`, `brain.js`)
- Anthropic API — `claude-sonnet-4-6` (chat), `claude-haiku-4-5` (memory extraction)
- Supabase (Postgres + pgvector) — all data and OAuth tokens
- Voyage AI `voyage-3.5` embeddings, 1024 dimensions
- Google Calendar + Gmail via googleapis OAuth
- Spotify Web API via OAuth
- OpenWeatherMap for weather
- cheerio for HTML text extraction
- Render free tier (Oregon), auto-deploys on push to main
- OpenAI Whisper API (transcription), ElevenLabs (TTS), ffmpeg 8.1.2 (local only)
- worker.js — a SEPARATE process from server.js, runs on the laptop in its own
  terminal, polls Supabase for render/upload jobs. NOT deployed to Render.

---

## Environment variables

Local `.env` and Render dashboard both need:

ANTHROPIC_API_KEY, SUPABASE_URL, SUPABASE_SERVICE_KEY, VOYAGE_API_KEY,
GOOGLE_CLIENT_ID, GOOGLE_CLIENT_SECRET, GOOGLE_REDIRECT_URI, APP_PASSWORD,
SPOTIFY_CLIENT_ID, SPOTIFY_CLIENT_SECRET, SPOTIFY_REDIRECT_URI,
OPENWEATHER_API_KEY

Redirect URIs differ between local and Render. On Render they must be the
live https URL. Locally, Spotify requires `http://127.0.0.1:3000/spotify/callback`
— Spotify rejects the word "localhost".

CRON_SECRET, DIGEST_EMAIL, ELEVENLABS_API_KEY, ELEVENLABS_VOICE_ID,
OPENAI_API_KEY, FFMPEG_PATH (optional, falls back to PATH)

---

## Supabase tables

RLS is **ON** for all tables. The service key bypasses it; the app works fine.
Do not turn RLS off — Supabase emails a critical security warning if you do.

| table | purpose | search function |
|---|---|---|
| `memories` | auto-extracted facts about Dennis | `match_memories` (threshold 0.4, count 8) |
| `documents` | PDF chunks for RAG | `match_documents` (threshold 0.3, count 6) |
| `journal` | personal entries | `match_journal` (threshold 0.25, count 5) |
| `google_tokens` | single row, id=1 | — |
| `spotify_tokens` | single row, id=1 | — |
| `app_pins` | bcrypt PIN hash, id=1 | — |

| `letters` | girlfriend's letters, private bucket + signed URLs | — |
| `seen_releases` | dedup for the bodycam sourcing monitors | — |
| `digest_runs` | logs each daily digest run (no_news/emailed/email_failed) | — |
| `video_jobs` | one row per clip through the pipeline | — |
| `claims` | evidence file per case, supports/complicates/disputed | — |
---

## Features

- **Chat + memory.** Every message goes to Haiku for fact extraction, gets
  embedded, stored. Relevant memories retrieved by vector similarity and
  injected into the system prompt each turn.
- **Google Calendar.** list / create / update / delete events.
- **Gmail.** search / read / send.
- **Weather.** OpenWeatherMap, defaults to Brooklyn Park (45.0941, -93.3563).
- **Spotify.** now playing, play, pause, skip, like, add to playlist, create
  playlist. Playback needs Premium *and* an active device somewhere.
- **3D brain.** Three.js r128 via CDN. Memories as clickable nodes on a
  fibonacci sphere. Only rebuilds on page load.
- **Document RAG.** Upload PDF → chunk (400 words) → embed → store. Search
  with citations.
- **Journal.** Save, search by meaning, get recent. PIN-protected.
- **PIN gate.** bcrypt. `PIN_PROTECTED_TOOLS` = search_emails, read_email,
  send_email, search_documents, save_journal, search_journal, recent_journal.
  Session flag resets on server restart.
- **Status bar.** Weather (background matches conditions, sun for clear/partly
  cloudy) blending into now-playing with blurred album art. Refreshes every 8s.
- **Study mode.** Green toggle in the header. Swaps `SYSTEM_PROMPT` for
  `STUDY_PROMPT` — Socratic tutoring, hints before answers.
- **Research agent.** `fetch_url` reads full web pages. `RESEARCH_RULES` is
  appended to *both* prompts and governs how sources are weighed and cited.
## Bodycam pipeline (source → YouTube)

The largest feature. Turns Chicago COPA police bodycam into vertical captioned
shorts, with a human approval gate before anything publishes.

- **Sourcing.** check_sources (COPA case portal), check_video_releases (COPA
  Vimeo RSS — the PRIMARY check, video releases don't appear in the portal
  stream), get_case_details (opens a case page, lists docs + Vimeo clips).
  Vimeo has no titles on the case page — oEmbed JSON has them, but fetch_url
  can't read JSON, so titles come via browser/curl. Downloads are manual
  (no tool can pull from Vimeo); 720p max.
- **Daily digest cron.** /cron/daily (CRON_SECRET auth, responds immediately
  then works so Render cold start doesn't blow the timeout) runs both checks
  and emails DIGEST_EMAIL. GitHub Actions pings it daily. digest_runs table
  is the only alarm that survives a broken emailer.
- **Understanding.** extract_audio (ffmpeg → 16kHz mono mp3), transcribe_audio
  (Whisper, 25MB cap, word or segment timestamps). Hallucination guard: if
  unique/total segments < 0.25, flag LIKELY HALLUCINATED — speechless clips
  return a looped phrase (Welsh YouTube sign-off). Consequence: only BWC
  footage works, not 3rd-party surveillance.
- **Claims.** save_claim / get_claims. Each fact carries source, date,
  verified (true ONLY if Dennis confirmed by ear), and supports_angle
  (supports/complicates/disputed/context). get_claims warns if a case has
  supporting claims but nothing complicating — structural guard against a
  one-sided file.
- **Jobs.** update_job / get_jobs. Status: downloaded → extracted →
  transcribed → scripted → voiced → rendered → awaiting_approval → approved →
  uploading → uploaded (or rejected). A skipped step is a stuck row, not a
  fabricated success.
- **Render (worker.js).** Vertical 9:16 scale-and-pad with blurred fill,
  timed drawtext captions from buildCaptionFilters (word-level, breaks on
  gaps > 1s), audio ducking (BWC audio breathes, ducks under narration,
  returns). Worker polls video_jobs, claims atomically, renders to ./renders/,
  marks awaiting_approval. Failure returns job to queue with a note.
- **Approval gate.** /review page — watch each render, approve or reject.
  Reject is a hard stop with reason saved. NOT PIN-gated (deliberate).
  Guarded so a job can't be double-decided.
- **YouTube upload (worker.js).** Approved jobs upload PRIVATE, tagged
  containsSyntheticMedia: true, #Shorts. Worker polls 'approved', uploads,
  marks 'uploaded'. You publish by hand in Studio — a second human gate.

## Letters (for girlfriend)

Separate letters.html/js page behind APP_PASSWORD only, NO PIN. She writes
letters (any length, photo, custom bg color/image), Dennis gets a glowing 💌
chip on the main page when one is unread. PRIVATE Supabase bucket + signed
URLs (1hr). Plain "Letters" nav link for both to write; chip only Dennis sees.
The /letters read view does NOT mark read, so her browsing sent letters
doesn't clear his chip.

---

## Gotchas that cost real time

- **`pdf-parse` must be `@1.1.1`.** v2 has an incompatible API and throws
  "pdfParse is not a function".
- **Missing `else if` handler branch.** Adding a tool means four edits:
  the function, the tool definition, `...spread` into the `tools:` array,
  *and* the `else if` branch in the loop. Forgetting the branch gives a silent
  "Unknown tool". This has happened at least five times.
- **`web_search` never logs.** Anthropic runs it server-side; it never reaches
  your handler loop, so `console.log("Claude is calling tool:")` never fires
  for it. Only locally-implemented tools appear in the terminal.
- **Node doesn't hot-reload.** Ctrl+C and restart after every `server.js` edit.
  Zombie processes: `taskkill /F /IM node.exe`.
- **Hard refresh** (Ctrl+Shift+R) after front-end edits. Browser caching has
  caused hours of confusion, including a fake "connected" OAuth page.
- **OAuth redirect URIs.** Google has separate boxes: "JavaScript origins"
  (domain only, rejects paths) and "redirect URIs" (needs the path). Getting
  these backwards produces a confusing error.
- **OpenWeatherMap keys take 1–2 hours to activate.** Until then, every call
  returns `401 Invalid API key`. This is not a bug.
- **Open-Meteo is unreachable** from Dennis's ISP *and* from Render. Abandoned.
- **Render free tier sleeps.** First request after idle takes 30–60s.

- **Memory extraction has no dedup by default.** Haiku sometimes emits the same
  fact twice, or you mention something twice, and both get stored. Duplicates
  eat slots in the top-8 recall. Exact-match check added before insert; it only
  catches byte-identical strings, so the extraction prompt must enforce
  consistent phrasing ("User..." / "Dennis...", never "I" or "You").

  - **Changing your Google password invalidates the refresh token.** Calendar and
  Gmail will fail with an auth error. Fix: visit /authorize again, approve, confirm
  a new row lands in google_tokens. Same applies to Spotify.

  - **Re-authorizing silently reuses old scopes.** Adding a scope (e.g.
  youtube.upload) and re-visiting /authorize does NOT re-prompt — Google hands
  back a token with the OLD scopes. Fix: revoke at
  myaccount.google.com/permissions first, THEN /authorize forces full consent.
- **Each Google API is enabled per-project.** youtube.upload scope isn't enough
  — the YouTube Data API must be turned on in Cloud Console, and takes a few
  minutes to propagate.
- **ffmpeg PATH doesn't refresh in a running process.** After installing ffmpeg,
  a running node OR a VS Code terminal keeps its old PATH. Fully restart VS Code,
  not just the terminal. Or set FFMPEG_PATH explicitly.
- **ffmpeg drawtext needs an explicit fontfile on Windows** —
  `fontfile='C\:/Windows/Fonts/arial.ttf'` (note the escaped colon), or it
  throws "Cannot load default config file".
---

## Lessons
### The fabrication rule over-fires into false confessions

The "never report a tool result you didn't produce" rule started running
backwards: Anna apologized for "never calling" extract_audio when the mp3 was
on disk and the terminal logged the call. A false confession is a fabrication
too. Added a clause: don't apply it backwards — check the actual result before
retracting a call that succeeded.

The cure both times was the same: go to GROUND TRUTH — the terminal, the
filesystem, the raw tool output — not Anna's account of herself. When she and
the evidence disagree, the evidence wins. This happened repeatedly; it's an
operating procedure now, not a one-off.

### Fabricated tool results appear at the end of long chains

generate_voiceover worked when asked alone. In a four-step chain it was
skipped, and she reported a plausible path, file size, and character count
for a file that was never written. Terminal showed no tool call.

Same family as "Read directly from Anthropic's announcement page" — a
specific, well-shaped, invented result. Added a prohibition to SYSTEM_PROMPT
("never report a tool result that didn't come from an actual tool call").

The structural fix is the job queue: each stage reads state from a row and
writes it back, so a skipped step shows as a stuck row rather than a claim.

### Prompt rules: prohibitions hold, obligations don't

"Never do X" works on the first try. The rule and the violation occupy the
same moment, so the rule is present exactly when it's needed. Every
prohibition written into `RESEARCH_RULES` held immediately — never cite a
failed fetch, never guess a URL, never claim a truncated page lacks something.

"Do Y" gets ignored. Nothing summons it. She sits down to write an answer and
the instruction to have done something beforehand never fires. Every obligation
failed at least once.

The fix is to nail the obligation to a trigger. Not "check the premise" but
**"WHEN a URL fails, your NEXT action is a web_search, BEFORE you write any
answer."** A when and a then. That version worked on a rule that had failed twice.

Still unsolved: "fetch the primary source instead of citing the snippet" is an
obligation with a weak trigger. She *offers* to do it rather than doing it.

Partly solved: "fetch the primary source instead of citing the snippet" fired
correctly on the California minimum wage question — she read Dube's NBER
abstract, 403'd on Cato, and reported both accurately. It failed on the
Phillips curve, where she offered to fetch and then didn't. Unclear what makes
the difference. Note: NBER and Cato serve PDFs, which fetchUrl rejects on
content-type. The obligation may be firing more often than the logs suggest.

Refined: prohibitions hold when they attach to a discrete decision ("never ask
for the PIN", "never cite a failed fetch"). They fail when they require
continuous vigilance across a long generation ("never quote more than fifteen
words"). The quote limit is nominally a prohibition and behaves like an
obligation, because compliance has to be maintained sentence by sentence.

### Silent failures are boolean checks that should have been magnitudes

`res.ok` — true or false. `text.length < 100` — true or false. Both passed.
Both useless. A NY Fed blog post returned 1,150 characters of navigation,
reported success, and got cited as a source.

The information was always in the number. Log the number. This bug was caught
by reading "1150" and knowing it was wrong.

Corollary: read every log line, not just the ones you're looking for. The
Haiku extractor once wrote *"I cannot access external URLs or browse the
internet"* into the permanent memories table, as a fact about Dennis. It
printed. Nobody read it.

---


- **Quote limit is leaky.** `RESEARCH_RULES` says fifteen words max from any
  source. She routinely exceeds it. Moving the rule to its own section at the
  end of the prompt helped, didn't fix. Next lever is probably not the prompt.
- **She won't fetch primary sources unprompted.** Offers instead. See lessons.
- **The premise rule over-applies.** She now refuses to fetch URLs Dennis hands
  her directly, treating an input as a claim. Needs narrowing: *a URL is an
  input, not an assertion — fetch it, then weigh it.*
- **Thin-page warning is untested.** The `<2000 chars` warning block was added
  but hasn't fired in a real run.
- **Citation quality.** She once cited a paper's literature-review setup
  sentence as support for the view that paper argues against. Watch for this.

---

## Deferred

**Multi-user** (users table → `user_id` on memories → per-user PIN, themes,
tokens). Correct in the abstract, wrong right now. It touches live data, adds
a permanent complexity tax to every query, and produces nothing visible until
several steps in. **Do this only when a second person actually uses Annalisya.**
Not before.

## Open threads

Known, not urgent, written down so they don't ambush me later.

- **Quote limit leaks.** RESEARCH_RULES caps quotes at 15 words; she runs past
  it on long research answers. Not a prompt problem — moving the rule around
  didn't fix it. Needs a different lever.

- **Checkmark tables conflate prediction with truth.** She uses ✅ for "the
  model predicts this" and ✅ for "this is true" in adjacent rows. Formatting
  asserting what the reasoning doesn't.

- **fetchUrl truncates PDFs at 12k characters, no pagination.** She reads the
  first ~10% of a long paper and sometimes offers to "fetch more," which she
  can't.

- **Dedup only catches byte-identical strings.** "Student is taking STAT 3011"
  and "Takes STAT 3011" both live in the table. Fix is semantic dedup (embed,
  compare similarity), not another phrasing rule — the table will always find
  a new way to word the same fact.

  
## Bodycam pipeline — what's proven vs. partial

PROVEN: every stage runs and was individually tested. Sourcing, transcription
(+ hallucination guard), claims, render layers, caption function (via
`node worker.js --captions`), approval gate, YouTube upload (tested live on a
placeholder render — uploaded private, deleted after).

PARTIAL / NOT WIRED:
- Transcript-on-job → caption render never confirmed end to end. The caption
  FUNCTION is proven; the plumbing from a job row into a real render is not.
  The only true test needs a clip with real speech — and the only such clips
  available are real deaths, which I decided not to render. So this is blocked
  by choice, not by a bug.
- No save_script tool — narration/title/tags live in chat, not on the job.
- Story-scoring and redaction-flagging are Anna reading transcripts by prompt,
  not dedicated tools.

DEFERRED (need a published video first, or are their own project):
- Analytics learning loop, upload scheduling, intro/outro bookends.
- Multi-state sourcing beyond Chicago/COPA — every source is its own parser.

## The judgment that isn't in the code

The pipeline can turn a real person's death into a monetized short in minutes.
Reed, French, Rivera — every case COPA releases video for is a killing. The
thing that stops the machine from making those isn't a tool or a rule — it's
the decision to look at the footage and say "the machine can, but I shouldn't."
The approval gate exists to force that pause. Build nothing that removes it.