// === Spotify: all playback + playlist functions ===
const { createClient } = require("@supabase/supabase-js");
const supabase = createClient(process.env.SUPABASE_URL, process.env.SUPABASE_SERVICE_KEY);

const SPOTIFY_SCOPES = [
  "user-read-currently-playing",
  "user-read-playback-state",
  "user-modify-playback-state",
  "user-top-read",
  "user-library-modify",
  "user-library-read",
  "playlist-read-private",
  "playlist-modify-public",
  "playlist-modify-private"
].join(" ");

let spotifyToken = null;

async function loadSpotifyToken() {
  try {
    const { data } = await supabase.from("spotify_tokens").select("token").eq("id", 1).single();
    if (data && data.token) {
      spotifyToken = data.token;
      console.log("Loaded Spotify token from Supabase.");
    } else {
      console.log("No saved Spotify token found.");
    }
  } catch (err) {
    console.log("Could not load Spotify token:", err.message);
  }
}

async function getSpotifyAccessToken() {
  if (!spotifyToken) return null;
  const ageMs = Date.now() - (spotifyToken.obtained_at || 0);
  const expiresMs = (spotifyToken.expires_in || 3600) * 1000;
  if (ageMs < expiresMs - 60000) return spotifyToken.access_token;

  try {
    const res = await fetch("https://accounts.spotify.com/api/token", {
      method: "POST",
      headers: {
        "Content-Type": "application/x-www-form-urlencoded",
        "Authorization": "Basic " + Buffer.from(
          process.env.SPOTIFY_CLIENT_ID + ":" + process.env.SPOTIFY_CLIENT_SECRET
        ).toString("base64")
      },
      body: new URLSearchParams({
        grant_type: "refresh_token",
        refresh_token: spotifyToken.refresh_token
      })
    });
    const refreshed = await res.json();
    if (refreshed.access_token) {
      spotifyToken.access_token = refreshed.access_token;
      spotifyToken.expires_in = refreshed.expires_in;
      spotifyToken.obtained_at = Date.now();
      if (refreshed.refresh_token) spotifyToken.refresh_token = refreshed.refresh_token;
      await supabase.from("spotify_tokens").upsert({ id: 1, token: spotifyToken, updated_at: new Date().toISOString() });
      console.log("Spotify token refreshed.");
      return spotifyToken.access_token;
    }
    console.log("Spotify refresh failed:", refreshed);
    return null;
  } catch (err) {
    console.log("Spotify refresh error:", err.message);
    return null;
  }
}

async function getNowPlaying() {
  const accessToken = await getSpotifyAccessToken();
  if (!accessToken) return { error: "Spotify not connected" };
  const res = await fetch("https://api.spotify.com/v1/me/player/currently-playing", {
    headers: { "Authorization": "Bearer " + accessToken }
  });
  if (res.status === 204) return { playing: false, message: "Nothing is currently playing." };
  const data = await res.json();
  if (!data.item) return { playing: false, message: "Nothing is currently playing." };
  return {
    playing: data.is_playing,
    song: data.item.name,
    artist: data.item.artists.map(a => a.name).join(", "),
    album: data.item.album.name,
    albumArt: data.item.album.images && data.item.album.images.length ? data.item.album.images[0].url : null
  };
}

async function playSong(query) {
  const accessToken = await getSpotifyAccessToken();
  if (!accessToken) return { error: "Spotify not connected" };
  const searchRes = await fetch(
    "https://api.spotify.com/v1/search?q=" + encodeURIComponent(query) + "&type=track&limit=1",
    { headers: { "Authorization": "Bearer " + accessToken } }
  );
  const searchData = await searchRes.json();
  if (!searchData.tracks || !searchData.tracks.items.length) return { error: "Couldn't find that song on Spotify." };
  const track = searchData.tracks.items[0];
  const playRes = await fetch("https://api.spotify.com/v1/me/player/play", {
    method: "PUT",
    headers: { "Authorization": "Bearer " + accessToken, "Content-Type": "application/json" },
    body: JSON.stringify({ uris: [track.uri] })
  });
  if (playRes.status === 404) return { error: "No active Spotify device found. Open Spotify on a device first, then try again." };
  if (playRes.status === 403) return { error: "Playback control requires Spotify Premium and an active device." };
  if (playRes.status !== 204 && playRes.status !== 200) {
    const errData = await playRes.json().catch(() => ({}));
    return { error: "Could not start playback.", details: errData };
  }
  return { playing: true, song: track.name, artist: track.artists.map(a => a.name).join(", ") };
}

async function pausePlayback() {
  const accessToken = await getSpotifyAccessToken();
  if (!accessToken) return { error: "Spotify not connected" };
  const res = await fetch("https://api.spotify.com/v1/me/player/pause", {
    method: "PUT",
    headers: { "Authorization": "Bearer " + accessToken }
  });
  if (res.status === 404) return { error: "No active device found." };
  return { paused: true };
}

async function skipTrack() {
  const accessToken = await getSpotifyAccessToken();
  if (!accessToken) return { error: "Spotify not connected" };
  const res = await fetch("https://api.spotify.com/v1/me/player/next", {
    method: "POST",
    headers: { "Authorization": "Bearer " + accessToken }
  });
  if (res.status === 404) return { error: "No active device found." };
  return { skipped: true };
}

async function likeSong() {
  const accessToken = await getSpotifyAccessToken();
  if (!accessToken) return { error: "Spotify not connected" };
  const npRes = await fetch("https://api.spotify.com/v1/me/player/currently-playing", {
    headers: { "Authorization": "Bearer " + accessToken }
  });
  if (npRes.status === 204) return { error: "Nothing is currently playing to like." };
  const npData = await npRes.json();
  if (!npData.item) return { error: "Nothing is currently playing to like." };
  const trackId = npData.item.id;
  await fetch("https://api.spotify.com/v1/me/tracks?ids=" + trackId, {
    method: "PUT",
    headers: { "Authorization": "Bearer " + accessToken }
  });
  return { liked: true, song: npData.item.name, artist: npData.item.artists.map(a => a.name).join(", ") };
}

async function findPlaylist(name) {
  const accessToken = await getSpotifyAccessToken();
  if (!accessToken) return null;
  const res = await fetch("https://api.spotify.com/v1/me/playlists?limit=50", {
    headers: { "Authorization": "Bearer " + accessToken }
  });
  const data = await res.json();
  if (!data.items) return null;
  return data.items.find(p => p.name.toLowerCase() === name.toLowerCase())
    || data.items.find(p => p.name.toLowerCase().includes(name.toLowerCase())) || null;
}

async function addToPlaylist(songQuery, playlistName) {
  const accessToken = await getSpotifyAccessToken();
  if (!accessToken) return { error: "Spotify not connected" };
  const searchRes = await fetch(
    "https://api.spotify.com/v1/search?q=" + encodeURIComponent(songQuery) + "&type=track&limit=1",
    { headers: { "Authorization": "Bearer " + accessToken } }
  );
  const searchData = await searchRes.json();
  if (!searchData.tracks || !searchData.tracks.items.length) return { error: "Couldn't find that song." };
  const track = searchData.tracks.items[0];
  const playlist = await findPlaylist(playlistName);
  if (!playlist) return { error: "Couldn't find a playlist named '" + playlistName + "'." };
  await fetch("https://api.spotify.com/v1/playlists/" + playlist.id + "/tracks", {
    method: "POST",
    headers: { "Authorization": "Bearer " + accessToken, "Content-Type": "application/json" },
    body: JSON.stringify({ uris: [track.uri] })
  });
  return { added: true, song: track.name, artist: track.artists.map(a => a.name).join(", "), playlist: playlist.name };
}

async function createPlaylist(name) {
  const accessToken = await getSpotifyAccessToken();
  if (!accessToken) return { error: "Spotify not connected" };
  const meRes = await fetch("https://api.spotify.com/v1/me", {
    headers: { "Authorization": "Bearer " + accessToken }
  });
  const me = await meRes.json();
  const res = await fetch("https://api.spotify.com/v1/users/" + me.id + "/playlists", {
    method: "POST",
    headers: { "Authorization": "Bearer " + accessToken, "Content-Type": "application/json" },
    body: JSON.stringify({ name: name, public: false })
  });
  const playlist = await res.json();
  return { created: true, playlist: playlist.name };
}

// Let the callback route hand us a freshly-obtained token
function setSpotifyToken(tokens) {
  spotifyToken = tokens;
}

module.exports = {
  SPOTIFY_SCOPES,
  loadSpotifyToken,
  getSpotifyAccessToken,
  getNowPlaying,
  playSong,
  pausePlayback,
  skipTrack,
  likeSong,
  addToPlaylist,
  createPlaylist,
  setSpotifyToken
};