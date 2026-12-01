// Everything a non-developer might want to change lives here.

export const EXAMPLES = [
  "What does Purananuru say about universal brotherhood?",
  "யாதும் ஊரே யாவரும் கேளிர்",
  "Avvaiyar poems about generosity",
  "kadhal pathi purananuru paadal",
  "Tell me about war and valor in Purananuru",
];

export const GREETING = "வணக்கம் · Begin your reading";
export const GREETING_SUB = "Ask about a verse, a poet or a theme, in Tamil, English or Thanglish.";

export const SCRIPT_LABELS = { tamil: "Tamil", latin: "English", mixed: "Mixed", unknown: "Unknown" };

export const API = {
  config: "/api/config",
  chat: "/api/chat",
  dictionary: "/api/dictionary",
  verses: "/api/verses",
  thinais: "/api/thinais",
};

// Scores are shown exactly as the backend sends them: same key, same value, no rounding.
// The label only names the backend field. Add a line here if the backend exposes more.
export const SCORE_DEFS = [
  { key: "rerank_score", label: "Reranker score" },
  { key: "reranker_score", label: "Reranker score" },
  { key: "hybrid_score", label: "Hybrid score" },
  { key: "norm_dense_score", label: "Dense score (normalised by backend)" },
  { key: "norm_lexical_score", label: "Lexical score (normalised by backend)" },
  { key: "fuzzy_score", label: "Fuzzy trigram score" },
  { key: "cosine_distance", label: "Cosine distance" },
  { key: "distance", label: "Distance" },
  { key: "similarity", label: "Similarity" },
];

// First matching field wins.
export const POET_KEYS = ["poet", "poet_name", "author", "pulavar"];
export const THANGLISH_KEYS = ["text_thanglish", "thanglish", "transliteration", "explanation_thanglish"];

export const BOOKMARK_KEY = "sangam.bookmarks"; // localStorage key for saved verses

export const HISTORY_KEY = "sangam.history"; // localStorage key for chat history (this browser only)

// Welcome cards. act: "view:<name>" opens a section; anything else is sent as a real question.
export const CARDS = [
  // pos = which part of the picture stays in view (x% y%), so faces and rooftops are never cropped away.
  { t: "Understand Poem Meanings", d: "Explore explanations and interpretations.", img: "court", pos: "61% 22%", act: "Explain the meaning of யாதும் ஊரே யாவரும் கேளிர்" },
  { t: "Historical Context", d: "Learn about ancient Tamil society, kings, poets, and traditions.", img: "inscription", pos: "50% 45%", act: "Tell me about kings and poets of the Sangam age in Purananuru" },
  { t: "Tamil Literature", d: "Explore literary themes, cultural values, and historical references.", img: "literature", pos: "50% 50%", act: "Tell me about war and valor in Purananuru" },
  { t: "Multilingual Experience", d: "Explore literature in Tamil, English, and Tanglish.", img: "leaf", pos: "50% 36%", act: "kadhal pathi purananuru paadal" },
];

// Literary collections: each runs a real retrieval query.
export const COLLECTIONS = [
  { g: "By theme", t: "War & Valor", d: "Battlefields, heroes and the ethics of war.", img: "war", pos: "50% 22%", q: "Poems about war and valor" },
  { g: "By theme", t: "Generosity & Patronage", d: "Kings, bards and the gift economy.", img: "court", pos: "61% 22%", q: "Poems about generosity and patrons" },
  { g: "By theme", t: "Kingdoms & Cities", d: "Chera, Chola and Pandya worlds.", img: "city", pos: "50% 6%", q: "Poems about Chola, Pandya and Chera kings" },
  { g: "By theme", t: "Universal Brotherhood", d: "யாதும் ஊரே யாவரும் கேளிர்", q: "universal brotherhood" },
  { g: "By theme", t: "Impermanence & Death", d: "Elegies and reflections on mortality.", q: "Poems about death and impermanence" },
  { g: "By poet", t: "Avvaiyar", d: "Poems by Avvaiyar.", q: "Avvaiyar poems" },
  { g: "By poet", t: "Kapilar", d: "Poems by Kapilar.", q: "Kapilar poems" },
  { g: "By poet", t: "Kaniyan Poongundranar", d: "The poet of the famed brotherhood verse.", q: "Kaniyan Poongundranar poems" },
  { g: "By thinai", t: "Vetchi", d: "Cattle-raiding and the call to war.", q: "Vetchi thinai poems" },
  { g: "By thinai", t: "Vanji", d: "Invasion and conquest.", q: "Vanji thinai poems" },
  { g: "By thinai", t: "Kanchi", d: "Impermanence of life.", q: "Kanchi thinai poems" },
  { g: "By thinai", t: "Pothuviyal", d: "General themes of the heroic world.", q: "Pothuviyal thinai poems" },
];
