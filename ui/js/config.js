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

export const API = { config: "/api/config", chat: "/api/chat" };

// Scores are shown exactly as the backend sends them: same key, same value, no rounding.
// The label only names the backend field. Add a line here if the backend exposes more.
export const SCORE_DEFS = [
  { key: "rerank_score", label: "Reranker score" },
  { key: "reranker_score", label: "Reranker score" },
  { key: "hybrid_score", label: "Hybrid score" },
  { key: "norm_dense_score", label: "Dense score (normalised by backend)" },
  { key: "norm_lexical_score", label: "Lexical score (normalised by backend)" },
  { key: "cosine_distance", label: "Cosine distance" },
  { key: "distance", label: "Distance" },
  { key: "similarity", label: "Similarity" },
];

// First matching field wins.
export const POET_KEYS = ["poet", "poet_name", "author", "pulavar"];
export const THANGLISH_KEYS = ["text_thanglish", "thanglish", "transliteration", "explanation_thanglish"];

export const BOOKMARK_KEY = "sangam.bookmarks"; // localStorage key for saved verses
