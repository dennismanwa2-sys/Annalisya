// === Load tools and secrets ===
require("dotenv").config();
const express = require("express");
const Anthropic = require("@anthropic-ai/sdk");

// === Set up Supabase ===
const { createClient } = require("@supabase/supabase-js");
const supabase = createClient(
  process.env.SUPABASE_URL,
  process.env.SUPABASE_SERVICE_KEY
);

// === Helper: turn text into an embedding vector via Voyage ===
async function getEmbedding(text) {
  try {
    const res = await fetch("https://api.voyageai.com/v1/embeddings", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        "Authorization": "Bearer " + process.env.VOYAGE_API_KEY
      },
      body: JSON.stringify({
        model: "voyage-3.5",
        input: text
      })
    });
    const data = await res.json();
    if (!data.data || !data.data[0]) {
      console.log("Voyage returned no embedding:", JSON.stringify(data));
      return null;
    }
    return data.data[0].embedding;
  } catch (err) {
    console.log("Voyage call failed:", err.message);
    return null;
  }
}

const app = express();
app.use(express.json());
app.use(express.static("."));

// === Google setup (Calendar + Gmail) ===
const { google } = require("googleapis");
const fs = require("fs");

const oauth2Client = new google.auth.OAuth2(
  process.env.GOOGLE_CLIENT_ID,
  process.env.GOOGLE_CLIENT_SECRET,
  process.env.GOOGLE_REDIRECT_URI
);

// When Google refreshes the token, save the new version to Supabase
oauth2Client.on("tokens", async (tokens) => {
  try {
    const merged = { ...oauth2Client.credentials, ...tokens };
    await supabase
      .from("google_tokens")
      .upsert({ id: 1, token: merged, updated_at: new Date().toISOString() });
    console.log("Refreshed Google token saved.");
  } catch (err) {
    console.log("Could not save refreshed token:", err.message);
  }
});

// Load the Google token from Supabase on startup
async function loadGoogleToken() {
  try {
    const { data, error } = await supabase
      .from("google_tokens")
      .select("token")
      .eq("id", 1)
      .single();
    if (data && data.token) {
      oauth2Client.setCredentials(data.token);
      console.log("Loaded Google token from Supabase.");
    } else {
      console.log("No saved Google token found.");
    }
  } catch (err) {
    console.log("Could not load Google token:", err.message);
  }
}
loadGoogleToken();

const SCOPES = [
  "https://www.googleapis.com/auth/calendar.events",
  "https://www.googleapis.com/auth/gmail.readonly",
  "https://www.googleapis.com/auth/gmail.send"
];

app.get("/authorize", (req, res) => {
  const authUrl = oauth2Client.generateAuthUrl({
    access_type: "offline",
    scope: SCOPES,
    prompt: "consent"
  });
  res.redirect(authUrl);
});

app.get("/oauth2callback", async (req, res) => {
  try {
    const { code } = req.query;
    const { tokens } = await oauth2Client.getToken(code);
    oauth2Client.setCredentials(tokens);

    const { data, error } = await supabase
      .from("google_tokens")
      .upsert({ id: 1, token: tokens, updated_at: new Date().toISOString() })
      .select();

    if (error) {
      console.log("TOKEN SAVE FAILED:", JSON.stringify(error));
      return res.send("Connected to Google, but saving the token failed: " + error.message);
    }

    console.log("Google token saved to Supabase! Rows:", JSON.stringify(data));
res.send("Annalisya is now connected to your Google account! You can close this tab.");  } catch (error) {
    console.error("OAuth error:", error);
    res.send("Authorization failed: " + error.message);
  }
});

// === Calendar helper functions ===
const calendar = google.calendar({ version: "v3", auth: oauth2Client });

async function listEvents(timeMin, timeMax) {
  const result = await calendar.events.list({
    calendarId: "primary",
    timeMin: timeMin || new Date().toISOString(),
    timeMax: timeMax,
    singleEvents: true,
    orderBy: "startTime",
    maxResults: 20
  });
  return result.data.items.map(e => ({
    id: e.id,
    summary: e.summary,
    start: e.start.dateTime || e.start.date,
    end: e.end.dateTime || e.end.date
  }));
}

async function createEvent(summary, startTime, endTime) {
  const result = await calendar.events.insert({
    calendarId: "primary",
    requestBody: {
      summary: summary,
      start: { dateTime: startTime },
      end: { dateTime: endTime }
    }
  });
  return { created: true, link: result.data.htmlLink, summary: summary };
}

async function updateEvent(eventId, summary, startTime, endTime) {
  const patch = {};
  if (summary) patch.summary = summary;
  if (startTime) patch.start = { dateTime: startTime };
  if (endTime) patch.end = { dateTime: endTime };

  const result = await calendar.events.patch({
    calendarId: "primary",
    eventId: eventId,
    requestBody: patch
  });
  return { updated: true, summary: result.data.summary, link: result.data.htmlLink };
}

async function deleteEvent(eventId) {
  await calendar.events.delete({
    calendarId: "primary",
    eventId: eventId
  });
  return { deleted: true };
}

// === Gmail helper functions ===
const gmail = google.gmail({ version: "v1", auth: oauth2Client });

async function searchEmails(query, maxResults) {
  const list = await gmail.users.messages.list({
    userId: "me",
    q: query,
    maxResults: maxResults || 10
  });

  if (!list.data.messages) return [];

  const results = [];
  for (const msg of list.data.messages) {
    const full = await gmail.users.messages.get({
      userId: "me",
      id: msg.id,
      format: "metadata",
      metadataHeaders: ["From", "Subject", "Date"]
    });
    const headers = full.data.payload.headers;
    const getHeader = name => {
      const h = headers.find(h => h.name === name);
      return h ? h.value : "";
    };
    results.push({
      id: msg.id,
      from: getHeader("From"),
      subject: getHeader("Subject"),
      date: getHeader("Date"),
      snippet: full.data.snippet
    });
  }
  return results;
}

async function readEmail(messageId) {
  const full = await gmail.users.messages.get({
    userId: "me",
    id: messageId,
    format: "full"
  });

  const headers = full.data.payload.headers;
  const getHeader = name => {
    const h = headers.find(h => h.name === name);
    return h ? h.value : "";
  };

  function extractBody(payload) {
    if (payload.body && payload.body.data) {
      return Buffer.from(payload.body.data, "base64").toString("utf-8");
    }
    if (payload.parts) {
      for (const part of payload.parts) {
        if (part.mimeType === "text/plain" && part.body && part.body.data) {
          return Buffer.from(part.body.data, "base64").toString("utf-8");
        }
      }
      for (const part of payload.parts) {
        const nested = extractBody(part);
        if (nested) return nested;
      }
    }
    return "";
  }

  let body = extractBody(full.data.payload);
  if (body.length > 4000) body = body.slice(0, 4000) + "... [truncated]";

  return {
    from: getHeader("From"),
    subject: getHeader("Subject"),
    date: getHeader("Date"),
    body: body
  };
}

async function sendEmail(to, subject, body) {
  const message =
    `To: ${to}\r\n` +
    `Subject: ${subject}\r\n` +
    `Content-Type: text/plain; charset="UTF-8"\r\n\r\n` +
    body;

  const encoded = Buffer.from(message)
    .toString("base64")
    .replace(/\+/g, "-")
    .replace(/\//g, "_")
    .replace(/=+$/, "");

  const result = await gmail.users.messages.send({
    userId: "me",
    requestBody: { raw: encoded }
  });

  return { sent: true, to: to, subject: subject, id: result.data.id };
}

// === Weather helper (Open-Meteo — free, no API key) ===
async function getWeather(latitude, longitude) {
  try {
    const url = `https://api.open-meteo.com/v1/forecast?latitude=${latitude}&longitude=${longitude}&current=temperature_2m,apparent_temperature,precipitation,weather_code,wind_speed_10m&daily=temperature_2m_max,temperature_2m_min,precipitation_probability_max&temperature_unit=fahrenheit&wind_speed_unit=mph&timezone=auto&forecast_days=3`;

    const res = await fetch(url);
    const data = await res.json();

    if (!data.current) {
      return { error: "Could not fetch weather", details: data };
    }

    const codes = {
      0: "clear sky", 1: "mainly clear", 2: "partly cloudy", 3: "overcast",
      45: "foggy", 48: "foggy", 51: "light drizzle", 53: "drizzle", 55: "heavy drizzle",
      61: "light rain", 63: "rain", 65: "heavy rain", 71: "light snow", 73: "snow",
      75: "heavy snow", 80: "rain showers", 81: "rain showers", 82: "heavy rain showers",
      95: "thunderstorm", 96: "thunderstorm with hail", 99: "thunderstorm with hail"
    };

    return {
      current_temp: Math.round(data.current.temperature_2m),
      feels_like: Math.round(data.current.apparent_temperature),
      conditions: codes[data.current.weather_code] || "unknown",
      wind_mph: Math.round(data.current.wind_speed_10m),
      today_high: Math.round(data.daily.temperature_2m_max[0]),
      today_low: Math.round(data.daily.temperature_2m_min[0]),
      rain_chance_today: data.daily.precipitation_probability_max[0] + "%"
    };
  } catch (err) {
    console.log("Weather fetch failed:", err.message);
    return { error: "Weather fetch failed: " + err.message };
  }
}

const calendarTools = [
  {
    name: "list_events",
    description: "Get the user's upcoming calendar events. Use when they ask what's on their schedule, or when you need to find an event's id before editing or deleting it. Returns each event's id, title, start, and end.",
    input_schema: {
      type: "object",
      properties: {
        timeMin: { type: "string", description: "Start of range, ISO 8601 format. Defaults to now if omitted." },
        timeMax: { type: "string", description: "End of range, ISO 8601 format. Optional." }
      }
    }
  },
  {
    name: "create_event",
    description: "Create a new event on the user's calendar. Always confirm details with the user before calling this.",
    input_schema: {
      type: "object",
      properties: {
        summary: { type: "string", description: "Event title" },
        startTime: { type: "string", description: "Start time, ISO 8601 format with timezone, e.g. 2026-06-22T16:00:00-05:00" },
        endTime: { type: "string", description: "End time, ISO 8601 format with timezone" }
      },
      required: ["summary", "startTime", "endTime"]
    }
  },
  {
    name: "update_event",
    description: "Edit an existing event (change its title or time). First use list_events to find the event's id. Always confirm the change with the user before calling this. Only pass the fields you want to change.",
    input_schema: {
      type: "object",
      properties: {
        eventId: { type: "string", description: "The id of the event to edit (from list_events)." },
        summary: { type: "string", description: "New title (optional)." },
        startTime: { type: "string", description: "New start time, ISO 8601 with timezone (optional)." },
        endTime: { type: "string", description: "New end time, ISO 8601 with timezone (optional)." }
      },
      required: ["eventId"]
    }
  },
  {
    name: "delete_event",
    description: "Delete an event from the user's calendar. First use list_events to find the event's id. IMPORTANT: Always show the user exactly which event you're about to delete and get explicit confirmation before calling this. Deleting is irreversible.",
    input_schema: {
      type: "object",
      properties: {
        eventId: { type: "string", description: "The id of the event to delete (from list_events)." }
      },
      required: ["eventId"]
    }
  }
];

const gmailTools = [
  {
    name: "search_emails",
    description: "Search the user's Gmail inbox. Use for questions like 'when did X email me', 'find emails about my order', or 'package/delivery emails'.\n\nCRITICAL SEARCH RULES:\n- Gmail matches ALL words by default (space = AND). Multiple words like 'package delivered received' requires ALL three, which usually finds nothing.\n- ALWAYS combine alternative words with OR. Example: '(delivered OR order OR package OR shipped)'.\n- Keep queries SHORT and broad. One or two concepts max.\n- If you know the sender, prefer 'from:'.\n- If a search returns no results, ALWAYS try again with broader/fewer words before telling the user nothing was found.\n\nReturns sender, subject, date, snippet, AND the message id (needed to read full body).",
    input_schema: {
      type: "object",
      properties: {
        query: { type: "string", description: "Gmail search query. Combine synonyms with OR. Keep it broad." },
        maxResults: { type: "number", description: "How many emails to return. Default 10." }
      },
      required: ["query"]
    }
  },
  {
    name: "read_email",
    description: "Read the full body of a specific email. First use search_emails to find the email and get its id, then call this with that id to read the complete message.",
    input_schema: {
      type: "object",
      properties: {
        messageId: { type: "string", description: "The id of the email to read (from search_emails results)." }
      },
      required: ["messageId"]
    }
  },
  {
    name: "send_email",
    description: "Send an email on the user's behalf. IMPORTANT: Before calling this, you MUST show the user the exact recipient, subject, and full body, and get their explicit confirmation to send. Never send without confirming first. Sending is irreversible.",
    input_schema: {
      type: "object",
      properties: {
        to: { type: "string", description: "Recipient email address" },
        subject: { type: "string", description: "Email subject line" },
        body: { type: "string", description: "Full email body text" }
      },
      required: ["to", "subject", "body"]
    }
  }
];

const weatherTools = [
  {
    name: "get_weather",
    description: "Get accurate current weather and forecast for a location. Use this for ANY weather question instead of web search. Dennis lives in Brooklyn Park, Minnesota (latitude 45.0941, longitude -93.3563) — use those coordinates by default unless he asks about a different place. For other cities, provide their latitude and longitude.",
    input_schema: {
      type: "object",
      properties: {
        latitude: { type: "number", description: "Latitude of the location. Default 45.0941 (Brooklyn Park, MN)." },
        longitude: { type: "number", description: "Longitude of the location. Default -93.3563 (Brooklyn Park, MN)." }
      },
      required: ["latitude", "longitude"]
    }
  }
];

// === Set up the Claude client ===
const anthropic = new Anthropic({
  apiKey: process.env.ANTHROPIC_API_KEY
});

// === The endpoint your browser will talk to ===
app.post("/chat", async (req, res) => {
  try {
    const clientPassword = req.headers["x-app-password"];
    if (clientPassword !== process.env.APP_PASSWORD) {
      return res.status(401).json({ error: "Unauthorized" });
    }

    const { messages, system } = req.body;

    const latestMessage = messages[messages.length - 1].content;
    const queryEmbedding = await getEmbedding(latestMessage);

    let memoryText = "";
    if (queryEmbedding) {
const { data: memoryRows, error: matchError } = await supabase.rpc(
        "match_memories",
        { query_embedding: queryEmbedding, match_count: 8, match_threshold: 0.4 }
      );
      if (matchError) console.log("Memory search error:", matchError);

      memoryText = memoryRows && memoryRows.length
        ? "Relevant things you remember about Dennis:\n" +
          memoryRows.map(row => "- " + row.content).join("\n")
        : "";
      console.log("Recalled memories:", memoryRows ? memoryRows.map(r => r.content) : "none");
    }

    const nowInfo = "Current date and time: " + new Date().toString();
    const fullSystem = system + "\n\n" + nowInfo + "\n\n" + memoryText;

    let workingMessages = [...messages];

    let finalResponse;
    while (true) {
      const response = await anthropic.messages.create({
        model: "claude-sonnet-4-6",
        max_tokens: 1000,
        system: fullSystem,
        messages: workingMessages,
        tools: [
          { type: "web_search_20250305", name: "web_search" },
          ...calendarTools,
          ...gmailTools,
          ...weatherTools
        ]
      });

      if (response.stop_reason === "tool_use") {
        workingMessages.push({ role: "assistant", content: response.content });

        const toolResults = [];
        for (const block of response.content) {
          if (block.type === "tool_use") {
            console.log("Claude is calling tool:", block.name, block.input);
            let result;
            try {
              if (block.name === "list_events") {
                result = await listEvents(block.input.timeMin, block.input.timeMax);
              } else if (block.name === "create_event") {
                result = await createEvent(block.input.summary, block.input.startTime, block.input.endTime);
              } else if (block.name === "update_event") {
                result = await updateEvent(block.input.eventId, block.input.summary, block.input.startTime, block.input.endTime);
              } else if (block.name === "delete_event") {
                result = await deleteEvent(block.input.eventId);
              } else if (block.name === "search_emails") {
                result = await searchEmails(block.input.query, block.input.maxResults);
              } else if (block.name === "read_email") {
                result = await readEmail(block.input.messageId);
              } else if (block.name === "send_email") {
                result = await sendEmail(block.input.to, block.input.subject, block.input.body);
              } else if (block.name === "get_weather") {
                result = await getWeather(block.input.latitude, block.input.longitude);
              } else {
                result = { error: "Unknown tool" };
              }
            } catch (toolErr) {
              result = { error: toolErr.message };
            }
            toolResults.push({
              type: "tool_result",
              tool_use_id: block.id,
              content: JSON.stringify(result)
            });
          }
        }

        workingMessages.push({ role: "user", content: toolResults });
      } else {
        finalResponse = response;
        break;
      }
    }

    const lastUserMessage = messages[messages.length - 1].content;
    const extraction = await anthropic.messages.create({
      model: "claude-haiku-4-5",
      max_tokens: 300,
      system: `You extract durable personal facts about the user from their message.

Save personal facts: their name, pets, family, friends, where they live, school, work, hobbies, preferences, goals, decisions, opinions, experiences — any lasting detail about who they are.

Do NOT save: questions, requests for help, or chitchat with no personal info.

Output rules (follow exactly):
- Write each fact as a short statement on its own line, no bullets, no commentary.
- Output ONLY the facts, nothing else. No preamble, no explanation, no parentheses.
- If there is nothing personal to save, output exactly the single word: NONE
- Never output anything besides facts or the word NONE.`,
      messages: [{ role: "user", content: lastUserMessage }]
    });

    const extractedText = extraction.content
      .filter(block => block.type === "text")
      .map(block => block.text)
      .join("\n")
      .trim();
    console.log("Extracted facts:", extractedText);

    if (extractedText && extractedText.toUpperCase() !== "NONE") {
      const facts = extractedText
        .split("\n")
        .map(line => line.trim())
        .filter(line => line && line.toUpperCase() !== "NONE");

      for (const fact of facts) {
        const embedding = await getEmbedding(fact.trim());
        if (!embedding) {
          console.log("Skipped saving (no embedding):", fact.trim());
          continue;
        }
        const { error: insertError } = await supabase
          .from("memories")
          .insert({ content: fact.trim(), embedding: embedding });
        if (insertError) {
          console.log("Supabase insert error:", insertError);
        } else {
          console.log("Saved fact (with embedding):", fact.trim());
        }
      }
    }

    res.json(finalResponse);
  } catch (error) {
    console.error("Server error:", error);
    res.status(500).json({ error: error.message });
  }
});

// === Return saved memories for the brain visualization ===
app.get("/memories", async (req, res) => {
  try {
    // Password gate (sent as a query param since this is a GET from the browser)
    if (req.query.password !== process.env.APP_PASSWORD) {
      return res.status(401).json({ error: "Unauthorized" });
    }

    const { data, error } = await supabase
      .from("memories")
      .select("id, content")
      .order("id", { ascending: true });

    if (error) {
      console.log("Memories fetch error:", error);
      return res.status(500).json({ error: error.message });
    }

    res.json(data || []);
  } catch (error) {
    console.error("Memories endpoint error:", error);
    res.status(500).json({ error: error.message });
  }
});

// === Start the server ===
const PORT = process.env.PORT || 3000;
app.listen(PORT, () => {
  console.log(`Annalisya server running at http://localhost:${PORT}`);
});