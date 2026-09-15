// === Notes: save/retrieve/delete class material by name ===
const { createClient } = require("@supabase/supabase-js");
const supabase = createClient(process.env.SUPABASE_URL, process.env.SUPABASE_SERVICE_KEY);

async function saveNote(title, content) {
  if (!title || !title.trim()) return { error: "A note needs a title." };
  if (!content || !content.trim()) return { error: "A note needs content." };

  const clean = title.trim();

  // Upsert on title (case-insensitive): re-saving the same name updates it.
  const { data: existing } = await supabase
    .from("notes").select("id").ilike("title", clean).maybeSingle();

  if (existing) {
    const { error } = await supabase.from("notes")
      .update({ content: content.trim(), title: clean, updated_at: new Date().toISOString() })
      .eq("id", existing.id);
    if (error) return { error: error.message };
    console.log(`Note updated: "${clean}"`);
    return { saved: true, title: clean, updated: true };
  }

  const { error } = await supabase.from("notes")
    .insert({ title: clean, content: content.trim() });
  if (error) return { error: error.message };
  console.log(`Note saved: "${clean}"`);
  return { saved: true, title: clean };
}

async function listNotes() {
  const { data, error } = await supabase
    .from("notes").select("title, updated_at").order("updated_at", { ascending: false });
  if (error) return { error: error.message };
  if (!data || data.length === 0) return { notes: [], message: "No saved notes yet." };
  return {
    notes: data.map(n => ({
      title: n.title,
      last_updated: new Date(n.updated_at).toLocaleDateString()
    }))
  };
}

async function getNote(title) {
  if (!title) return { error: "Which note? Give me its title." };
  const { data, error } = await supabase
    .from("notes").select("title, content, updated_at").ilike("title", title.trim()).maybeSingle();
  if (error) return { error: error.message };
  if (!data) return { found: false, message: `No note named "${title}". Use list_notes to see what's saved.` };
  return {
    found: true,
    title: data.title,
    content: data.content,
    last_updated: new Date(data.updated_at).toLocaleDateString()
  };
}

async function deleteNote(title) {
  if (!title) return { error: "Which note to delete? Give me its title." };
  const { data, error } = await supabase
    .from("notes").delete().ilike("title", title.trim()).select();
  if (error) return { error: error.message };
  if (!data || data.length === 0) return { deleted: false, message: `No note named "${title}" to delete.` };
  console.log(`Note deleted: "${title}"`);
  return { deleted: true, title: title.trim() };
}

module.exports = { saveNote, listNotes, getNote, deleteNote };