// pushover.js — tiny Pushover client for sending notes to your phone/watch.
//
// Needs two values from https://pushover.net (both free to obtain; the iOS app
// is a one-time ~$5):
//   PUSHOVER_USER  — your user key (shown on the Pushover dashboard)
//   PUSHOVER_TOKEN — an application/API token you create under "Create an
//                    Application/API Token"
// Put both in your .env. If either is missing, notifications are skipped.

function createPushover(opts = {}) {
  const user = opts.user || process.env.PUSHOVER_USER;
  const token = opts.token || process.env.PUSHOVER_TOKEN;

  if (!user || !token) {
    console.warn(
      "[pushover] PUSHOVER_USER / PUSHOVER_TOKEN not set — phone notifications off."
    );
    return null;
  }

  async function send(title, message, extra = {}) {
    const body = new URLSearchParams({
      token,
      user,
      title: title || "Anna",
      message: message || "",
      ...extra, // e.g. priority, sound, url
    });
    const res = await fetch("https://api.pushover.net/1/messages.json", {
      method: "POST",
      headers: { "Content-Type": "application/x-www-form-urlencoded" },
      body,
    });
    if (!res.ok) {
      const txt = await res.text().catch(() => "");
      throw new Error(`Pushover HTTP ${res.status}: ${txt}`);
    }
    return res.json();
  }

  return { send };
}

module.exports = { createPushover };
