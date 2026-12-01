import { EXAMPLES, GREETING, GREETING_SUB, SCRIPT_LABELS, API, SCORE_DEFS, POET_KEYS, THANGLISH_KEYS, BOOKMARK_KEY, HISTORY_KEY, CARDS, COLLECTIONS } from "./config.js";
import { setupDemoTour } from "./demo_tour.js?v=20261120_clean_btn";

const $ = (id) => document.getElementById(id);
const log = $("log"), form = $("composer"), q = $("q"), sendBtn = $("send");
const reduce = matchMedia("(prefers-reduced-motion: reduce)").matches;
let provider = "auto", busy = false, ctl = null;

/* ---------- helpers ---------- */
function el(tag, cls, text) {
  const n = document.createElement(tag);
  if (cls) n.className = cls;
  if (text != null) n.textContent = text;
  return n;
}
const esc = (s) => s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
const inline = (s) => s.replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>").replace(/(^|[\s>])\*(?!\s)(.+?)\*/g, "$1<em>$2</em>");

/* Final, safe formatting of the finished answer. The text is escaped first, so model output can never inject HTML.
   "Verse 12" mentions become clickable citations. */
function mdFinal(text) {
  const html = esc(text).split(/\n{2,}/).map((block) => {
    const lines = block.split("\n");
    if (lines.every((l) => /^\s*[-*] /.test(l))) return "<ul>" + lines.map((l) => "<li>" + inline(l.replace(/^\s*[-*] /, "")) + "</li>").join("") + "</ul>";
    return "<p>" + inline(lines.join("<br>")) + "</p>";
  }).join("");
  return html.replace(/(Verse|verse|பாடல்)\s*#?(\d+)/g, (m, _w, n) => `<button type="button" class="cite" data-v="${n}">${m}</button>`);
}

const nearBottom = () => log.scrollHeight - log.scrollTop - log.clientHeight < 180;
const scrollDown = () => { log.scrollTop = log.scrollHeight; };

/* ---------- bookmarks (saved in this browser only) ---------- */
let bms = (() => { try { return JSON.parse(localStorage.getItem(BOOKMARK_KEY) || "[]"); } catch { return []; } })();
const saveBms = () => { try { localStorage.setItem(BOOKMARK_KEY, JSON.stringify(bms)); } catch { /* storage unavailable */ } };
const isBm = (n) => bms.some((b) => String(b.n) === String(n));

function toggleBm(v) {
  const n = v.verse_number;
  bms = isBm(n) ? bms.filter((b) => String(b.n) !== String(n)) : [...bms, { n, title: v.title || "", thinai: v.thinai || "" }];
  saveBms(); renderSaved(); syncStars();
}
function syncStars() {
  document.querySelectorAll(".verse-leaf").forEach((d) => {
    const b = d.querySelector(".bm"), on = isBm(d.dataset.v);
    b.setAttribute("aria-pressed", on); b.textContent = on ? "★" : "☆";
  });
}
function renderSaved() { if (view === "bookmarks") showPanel("bookmarks"); }

/* ---------- renderers ---------- */
function renderMeta(meta) {
  const row = el("div", "meta");
  const add = (k, v) => { const s = el("span"); s.append(el("b", null, k + " "), document.createTextNode(v)); row.append(s); };
  add("Query language", SCRIPT_LABELS[meta.script] || meta.script);
  if (meta.is_thanglish) add("Read as", meta.transliterated);
  if (meta.extracted_verse_number) add("Verse", "#" + meta.extracted_verse_number);
  if (meta.extracted_author) add("Poet", meta.extracted_author);
  if (meta.extracted_thinai) add("Thinai", meta.extracted_thinai);
  add("Found", meta.result_count + " verse(s)");
  return row;
}

/* Scores are printed exactly as received: no rounding, no recalculation. */
function scoresBlock(v) {
  const box = el("div", "scores"), seen = new Set();
  const add = (key, label) => {
    seen.add(key);
    const r = el("div", "score"); r.title = "field: " + key;
    r.append(el("span", null, label), el("code", null, String(v[key])));
    box.append(r);
  };
  SCORE_DEFS.forEach((d) => { if (v[d.key] != null && v[d.key] !== "" && !seen.has(d.key)) add(d.key, d.label); });
  Object.keys(v).forEach((k) => {
    if (!seen.has(k) && /score|distance|similarity/i.test(k) && ["number", "string"].includes(typeof v[k]) && v[k] !== "") add(k, k);
  });
  if (!box.children.length) box.append(el("div", "score none", "Score unavailable"));
  return box;
}

function buildGlossaryDetails(glossary) {
  const gd = el("details", "gloss");
  gd.append(el("summary", null, `Word-by-word glossary (${glossary.length})`));
  glossary.forEach((g) => {
    const item = el("div", "gloss-item");
    item.append(el("b", null, g.phrase || ""));
    const parts = [g.english, g.modern_tamil && `Tamil: ${g.modern_tamil}`, g.grammar && `[${g.grammar}]`].filter(Boolean);
    if (parts.length) item.append(document.createTextNode(parts.join(" · ")));
    gd.append(item);
  });
  return gd;
}

function sources(meta, results) {
  const wrap = el("div", "src-wrap");
  const s = el("div", "src"); s.append(el("span", "slabel", "Cited verses"));
  results.forEach((v) => {
    const c = el("button", "vchip"); c.type = "button";
    const t = el("span", "t", v.title || ""), tip = el("span", "vtip");
    tip.append(el("b", null, `Verse ${v.verse_number ?? "?"}${v.title ? " · " + v.title : ""}`), el("u", null, "Click to open"));
    c.append(el("i", null, "Verse " + (v.verse_number ?? "?")), t, tip);
    c.onclick = () => openDrawer(v); s.append(c);
  });
  wrap.append(s);

  if (meta || results.length) {
    const det = el("details", "rtrace");
    const langLabel = meta ? (SCRIPT_LABELS[meta.script] || meta.script || "") : "";
    det.append(el("summary", null, `Retrieval details (${results.length} verse${results.length === 1 ? "" : "s"}${langLabel ? " · " + langLabel : ""})`));
    if (meta) det.append(renderMeta(meta));
    const list = el("div", "scores-list");
    results.forEach((v) => {
      const cardBox = el("div", "score-card");
      cardBox.append(el("div", "score-card-head", `Verse ${v.verse_number ?? "?"}${v.title ? " · " + v.title : ""}`));
      cardBox.append(scoresBlock(v));
      list.append(cardBox);
    });
    det.append(list);
    wrap.append(det);
  }
  return wrap;
}
const citeClick = (get) => async (e) => {
  const c = e.target.closest(".cite"); if (!c) return;
  const num = c.dataset.v;
  const v = (get() || []).find((r) => String(r.verse_number) === num);
  if (v) { openDrawer(v); return; }
  if (!num) return;
  try {
    const res = await fetch(`${API.verses}/${encodeURIComponent(num)}`);
    if (!res.ok) return;
    openDrawer(await res.json());
  } catch { /* ignore network errors for inline citation click */ }
};
function openDrawer(v) {
  const body = $("dbody"), d = card(v, true);
  d.querySelector("summary").addEventListener("click", (e) => e.preventDefault());
  body.replaceChildren(d); syncStars();
  $("drawer").classList.add("open"); $("drawer").setAttribute("aria-hidden", "false");
  if (!v.glossary && v.verse_number != null) {
    fetch(`${API.verses}/${encodeURIComponent(v.verse_number)}`)
      .then((r) => (r.ok ? r.json() : null))
      .then((full) => {
        if (!full || !Array.isArray(full.glossary) || !full.glossary.length) return;
        v.glossary = full.glossary;
        const vbody = d.querySelector(".vbody");
        if (vbody && !vbody.querySelector(".gloss") && body.contains(d)) vbody.append(buildGlossaryDetails(full.glossary));
      })
      .catch(() => { /* glossary optional */ });
  }
}
const closeDrawer = () => { $("drawer").classList.remove("open"); $("drawer").setAttribute("aria-hidden", "true"); };

function card(v, open) {
  const d = el("details", "verse-leaf");
  d.dataset.v = v.verse_number; d.open = open;
  const s = el("summary");
  const bm = el("button", "bm", "☆");
  bm.type = "button"; bm.setAttribute("aria-label", "Bookmark this verse");
  bm.onclick = (e) => { e.preventDefault(); e.stopPropagation(); toggleBm(v); };
  s.append(el("span", "vno", "Verse " + (v.verse_number ?? "?")), el("span", "vtitle", v.title || ""), bm, el("i", "chev"));
  d.append(s);

  const body = el("div", "vbody");
  const poet = POET_KEYS.map((k) => v[k]).find(Boolean);
  const tags = el("div", "tags");
  [poet && "Poet: " + poet, v.thinai && "Thinai: " + v.thinai, v.thurai && "Thurai: " + v.thurai].filter(Boolean).forEach((t) => tags.append(el("span", null, t)));
  if (tags.children.length) body.append(tags);
  body.append(el("blockquote", "verse", v.text_original || ""));

  const th = THANGLISH_KEYS.map((k) => v[k]).find(Boolean);
  const panes = [["English", v.explanation_english, ""], ["தமிழ்", v.explanation_tamil, "ta"], ["Thanglish", th, ""]].filter((p) => p[1]);
  if (panes.length) {
    const tabs = el("div", "tabs"), pane = el("div", "pane " + panes[0][2]);
    tabs.setAttribute("role", "tablist");
    pane.textContent = panes[0][1];
    panes.forEach((p, i) => {
      const t = el("button", "tab", p[0]);
      t.type = "button"; t.setAttribute("role", "tab"); t.setAttribute("aria-selected", i === 0);
      t.onclick = () => {
        tabs.querySelectorAll(".tab").forEach((x) => x.setAttribute("aria-selected", x === t));
        pane.classList.add("out");
        setTimeout(() => { pane.textContent = p[1]; pane.className = "pane " + p[2]; }, reduce ? 0 : 160);
      };
      tabs.append(t);
    });
    body.append(tabs, pane);
  }
  if (Array.isArray(v.glossary) && v.glossary.length) body.append(buildGlossaryDetails(v.glossary));
  d.append(body);
  return d;
}

/* ---------- avatars and the Olai Suvadi leaf bundle ---------- */
const avatar = (who) => {
  const a = el("span", "av " + who); a.setAttribute("role", "img");
  a.setAttribute("aria-label", who === "bot" ? "Purananuru assistant" : "You"); return a;
};
const userMsg = (text, seed) => {
  const m = el("div", "msg user"), w = el("div", "askw"), a = el("div", "ask");
  a.append(document.createTextNode(text)); w.append(a); m.append(w, avatar("user")); return m;
};
function botRow(wrap) { const m = el("div", "msg bot"), c = el("div", "botcol"); m.append(avatar("bot"), c); wrap.append(m); return c; }

/* A small seeded random generator, so a saved chat redraws with exactly the same torn leaf edges. */
const mulberry = (a) => () => { a |= 0; a = (a + 0x6D2B79F5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };

/* Builds a clip-path polygon for a palm leaf: gently wavering top and bottom cuts, occasional chipped notches,
   and ragged, slightly diagonal ends. `amp` scales how rough the cut is. */
function leafPath(r, amp) {
  const edge = (a0, a1) => {
    const pts = []; let x = 0;
    while (x < 100) {
      let d = a0 + (a1 - a0) * (x / 100) + (r() - .5) * 3.2 * amp;
      if (r() < .09) d += (4 + r() * 8) * amp;
      pts.push([x, Math.max(0, d)]); x += 2.5 + r() * 6;
    }
    pts.push([100, Math.max(0, a1 + (r() - .5) * 3 * amp)]); return pts;
  };
  const end = () => {
    const pts = [], d = r() * 8 * amp, slope = (r() - .5) * 10 * amp; let y = 0;
    while (y < 100) { pts.push([y, Math.max(0, d + slope * (y / 100) + (r() - .5) * 5 * amp + (r() < .12 ? 6 * amp : 0))]); y += 7 + r() * 12; }
    pts.push([100, Math.max(0, d + slope + (r() - .5) * 4 * amp)]); return pts;
  };
  const T = edge(r() * 5 * amp, r() * 6 * amp), B = edge(r() * 6 * amp, r() * 5 * amp), R = end(), L = end(), f = (n) => n.toFixed(1);
  return "polygon(" + [
    ...T.map(([x, d]) => `${f(x)}% ${f(d)}px`),
    ...R.map(([y, d]) => `calc(100% - ${f(d)}px) ${f(y)}%`),
    ...B.slice().reverse().map(([x, d]) => `${f(x)}% calc(100% - ${f(d)}px)`),
    ...L.slice().reverse().map(([y, d]) => `${f(d)}px ${f(y)}%`),
  ].join(",") + ")";
}

/* The answer window: two leaves peeking out from behind the top leaf, cord holes, and the text on the front leaf. */
function olai(seed) {
  const r = mulberry(seed || 1), root = el("div", "olai tilt"), face = el("div", "analysis");
  const mark = el("img", "mark"); mark.src = "img/word-ink.png"; mark.alt = "புறநானூறு"; mark.height = 26;
  const head = el("div", "ahead"); head.append(el("div", "alabel", "Grounded answer"), mark); face.append(head);
  root.append(el("i", "roll"), face, el("i", "hole"));
  root.face = face; return root;
}

/* ---------- chat ---------- */
async function send(text) {
  text = text.trim();
  if (!text || busy) return;
  setBusy(true); ctl = new AbortController();
  conv.title ||= text.slice(0, 48); startChat(); const turn = { q: text, notes: [], seed: (Math.random() * 1e9) | 0 }; conv.turns.push(turn);

  const wrap = el("section", "answer");
  wrap.append(userMsg(text, turn.seed)); log.append(wrap); scrollDown();
  let col = null; const bot = () => (col ||= botRow(wrap));
  wrap.addEventListener("click", citeClick(() => turn.results));

  let an = null, tx = null, st = null, raw = "", found = null;
  try {
    const thinai = $("thinaiFilter")?.value || null;
    const res = await fetch(API.chat, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message: text, provider, top_k: +$("k").value, thinai }), signal: ctl.signal,
    });
    if (!res.ok || !res.body) throw new Error("Server returned " + res.status);

    const reader = res.body.getReader(), dec = new TextDecoder();
    let buf = "";
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      let i;
      while ((i = buf.indexOf("\n")) >= 0) {
        const line = buf.slice(0, i).trim(); buf = buf.slice(i + 1);
        if (!line) continue;
        let ev; try { ev = JSON.parse(line); } catch { continue; }
        const follow = nearBottom();

        if (ev.type === "meta") turn.meta = ev.meta;
        else if (ev.type === "results") {
          turn.results = found = ev.results;
          an = olai(turn.seed);
          tx = el("div", "text"); st = el("i", "stylus"); st.setAttribute("aria-hidden", "true");
          tx.append(st); an.face.append(tx); bot().append(an);
        }
        else if (ev.type === "token" && tx) {
          /* One span per real streamed chunk, inserted the moment it arrives. */
          raw += ev.text;
          tx.insertBefore(el("span", reduce ? "" : "tok", ev.text), st);
        }
        else if (ev.type === "notice") {
          if (ev.kind === "retrieval_only" && an) { an.remove(); an = tx = st = null; }
          turn.notes.push({ kind: "note", text: ev.text }); bot().append(el("p", "note", ev.text));
          if (ev.kind === "no_results") {
            const chips = el("div", "src"); chips.append(el("span", "slabel", "Try asking"));
            EXAMPLES.slice(0, 3).forEach((ex) => {
              const b = el("button", "vchip"); b.type = "button";
              b.append(el("span", "t", ex));
              b.onclick = () => ask(ex);
              chips.append(b);
            });
            bot().append(chips);
          }
        }
        else if (ev.type === "error") { turn.notes.push({ kind: "warn", text: ev.text }); bot().append(el("div", "warn", "⚠️ " + ev.text)); }
        if (follow) scrollDown();
      }
    }
  } catch (err) {
    if (err.name === "AbortError") { turn.notes.push({ kind: "note", text: "Response stopped." }); bot().append(el("p", "note", "Response stopped.")); } // user pressed Stop
    else { turn.notes.push({ kind: "warn", text: "Could not reach the server: " + err.message }); bot().append(el("div", "warn", "⚠️ Could not reach the server: " + err.message)); }
  } finally {
    if (tx) { if (raw) { tx.classList.add("done"); tx.innerHTML = mdFinal(raw); } else an.remove(); } // stylus stops with the stream
    if (found) { bot().append(sources(turn.meta, found)); syncStars(); scrollDown(); }
    turn.raw = raw; persist(); ctl = null;
    setBusy(false);
    q.focus();
  }
}

function setBusy(v) {
  busy = v; sendBtn.classList.toggle("stop", v); sendBtn.setAttribute("aria-label", v ? "Stop response" : "Send message"); sendBtn.title = v ? "Stop" : "";
  log.setAttribute("aria-busy", v);
  document.querySelectorAll(".tile").forEach((b) => (b.disabled = v));
}

/* ---------- conversations, history, sections ---------- */
const app = $("app"), panel = $("panel"), hist = $("hist"), hsearch = $("hsearch");
const loadH = () => { try { return JSON.parse(localStorage.getItem(HISTORY_KEY) || "[]"); } catch { return []; } };
let view = "chat", hs = loadH(), conv = { id: Date.now(), title: "", turns: [] };

function persist() {
  if (!conv.turns.some((t) => t.raw || t.results || t.notes.length)) return;
  conv.t = Date.now();
  if (!hs.includes(conv)) hs.unshift(conv);
  try { localStorage.setItem(HISTORY_KEY, JSON.stringify(hs.slice(0, 60))); } catch { /* storage unavailable */ }
  renderHist();
}
function setView(v) {
  view = v; app.dataset.view = v;
  document.querySelectorAll("#nav button").forEach((b) => (b.dataset.v === v ? b.setAttribute("aria-current", "page") : b.removeAttribute("aria-current")));
  if (v !== "chat") showPanel(v);
}
function startChat() { app.classList.add("chatting"); setView("chat"); }
function newChat() {
  if (busy) return;
  conv = { id: Date.now(), title: "", turns: [] };
  closeDrawer(); log.replaceChildren(); app.classList.remove("chatting"); setView("chat"); closeMenu(); q.focus(); renderHist();
}
function renderTurn(t) {
  const wrap = el("section", "answer"); t.seed ??= (Math.random() * 1e9) | 0;
  wrap.append(userMsg(t.q, t.seed));
  if (t.raw || t.results || t.notes.length) {
    const col = botRow(wrap);
    if (t.raw) { const an = olai(t.seed), tx = el("div", "text done"); tx.innerHTML = mdFinal(t.raw); an.face.append(tx); col.append(an); }
    if (t.results) col.append(sources(t.meta, t.results));
    t.notes.forEach((n) => col.append(n.kind === "warn" ? el("div", "warn", "⚠️ " + n.text) : el("p", "note", n.text)));
  }
  wrap.addEventListener("click", citeClick(() => t.results));
  log.append(wrap);
}
function openConv(c) {
  if (busy) return;
  conv = c; log.replaceChildren(); c.turns.forEach(renderTurn); syncStars();
  startChat(); closeMenu(); scrollDown(); renderHist();
}
function renderHist() {
  const term = hsearch.value.trim().toLowerCase(), day = 864e5, t0 = new Date().setHours(0, 0, 0, 0);
  const groups = { Today: [], Yesterday: [], "Previous days": [] };
  hs.filter((c) => !term || c.title.toLowerCase().includes(term)).forEach((c) => groups[c.t >= t0 ? "Today" : c.t >= t0 - day ? "Yesterday" : "Previous days"].push(c));
  hist.replaceChildren();
  let any = false;
  Object.entries(groups).forEach(([name, list]) => {
    if (!list.length) return; any = true;
    hist.append(el("h3", null, name));
    list.forEach((c) => {
      const row = el("div", "row" + (c === conv ? " on" : "")), it = el("button", "it", c.title || "Untitled");
      it.type = "button"; it.title = c.title; it.onclick = () => openConv(c);
      const x = el("button", "x", "✕"); x.type = "button"; x.setAttribute("aria-label", "Delete conversation");
      x.onclick = () => { hs = hs.filter((h) => h !== c); try { localStorage.setItem(HISTORY_KEY, JSON.stringify(hs)); } catch {} if (c === conv) newChat(); else renderHist(); };
      row.append(it, x); hist.append(row);
    });
  });
  if (!any) hist.append(el("p", "none", term ? "No matching chats." : "Your conversations will appear here."));
}
function ask(text) { if (busy) return; send(text); }
function showPanel(v) {
  panel.replaceChildren(); panel.scrollTop = 0;
  const head = (t, d) => panel.append(el("div", "banner " + v), el("h2", null, t), el("p", "lead", d));
  if (v === "collections") {
    head("Literary Collections", "Curated paths through the anthology. Each one runs a real search of the poems.");
    let last = "", box;
    COLLECTIONS.forEach((c) => {
      if (c.g !== last) { last = c.g; panel.append(el("div", "group", c.g)); box = el("div", "coll"); panel.append(box); }
      const b = el("button", "tile"); b.type = "button"; if (c.img) b.style.setProperty("--im", `url(/img/${c.img}.webp)`); if (c.pos) b.style.setProperty("--ipos", c.pos);
      b.append(el("b", null, c.t), el("span", null, c.d)); b.onclick = () => ask(c.q); box.append(b);
    });
  } else if (v === "dictionary") {
    head("Word Dictionary", "Search 9,597 Sangam word-by-word glossary entries in Tamil, Thanglish, or English.");
    const box = el("form", "dict-box");
    const inp = el("input"); inp.type = "search"; inp.placeholder = "Search word or meaning (e.g. கேளிர், kelir, generosity)...";
    inp.setAttribute("aria-label", "Search dictionary");
    const go = el("button", "vchip", "Search"); go.type = "submit";
    const list = el("div", "blist");
    const runLookup = async (term) => {
      const qTerm = term.trim();
      list.replaceChildren();
      if (!qTerm) { list.append(el("p", "note", "Enter a Tamil, Thanglish, or English word to look up.")); return; }
      list.append(el("p", "note", "Searching glossary..."));
      try {
        const res = await fetch(`${API.dictionary}?q=${encodeURIComponent(qTerm)}&limit=25`);
        if (!res.ok) throw new Error("Lookup failed (" + res.status + ")");
        const data = await res.json();
        list.replaceChildren();
        if (!data.entries || !data.entries.length) {
          list.append(el("p", "note", `No dictionary entries matched "${qTerm}".`));
          return;
        }
        data.entries.forEach((entry) => {
          const item = el("div", "dict-entry");
          const top = el("div", "dict-entry-head");
          top.append(el("span", "dict-phrase", entry.phrase || ""));
          const vbtn = el("button", "vchip", `Verse ${entry.verse_number}`); vbtn.type = "button";
          vbtn.onclick = async () => {
            try {
              const r = await fetch(`${API.verses}/${encodeURIComponent(entry.verse_number)}`);
              if (r.ok) openDrawer(await r.json());
            } catch { /* ignore */ }
          };
          top.append(vbtn);
          item.append(top);
          if (entry.english) item.append(el("div", null, entry.english));
          const metaParts = [entry.modern_tamil && `Tamil: ${entry.modern_tamil}`, entry.grammar && `Grammar: ${entry.grammar}`, entry.poet && `Poet: ${entry.poet}`].filter(Boolean);
          if (metaParts.length) item.append(el("div", "dict-meta", metaParts.join(" · ")));
          list.append(item);
        });
      } catch (err) {
        list.replaceChildren(el("div", "warn", "⚠️ Could not query dictionary: " + err.message));
      }
    };
    box.onsubmit = (e) => { e.preventDefault(); runLookup(inp.value); };
    box.append(inp, go);
    panel.append(box, list);
    list.append(el("p", "note", "Try searching கேளிர், புறநானூறு, kelir, friendship, or bravery."));
  } else {
    head("Bookmarks", "Verses you have saved in this browser.");
    if (!bms.length) { const e = el("div", "empty"); const i = el("img"); i.src = "img/icon.png"; i.width = i.height = 56; i.alt = ""; e.append(i, el("p", null, "Tap ☆ on any verse to keep it here.")); panel.append(e); return; }
    const l = el("div", "blist");
    bms.forEach((b) => {
      const r = el("div", "row"), o = el("button", "it", `Verse ${b.n}${b.title ? " · " + b.title : ""}`); o.type = "button"; o.onclick = () => ask("verse " + b.n);
      const x = el("button", "x", "✕"); x.type = "button"; x.setAttribute("aria-label", "Remove bookmark");
      x.onclick = () => { bms = bms.filter((y) => String(y.n) !== String(b.n)); saveBms(); syncStars(); showPanel("bookmarks"); };
      r.append(o, x); l.append(r);
    });
    panel.append(l);
  }
}

async function loadProviders() {
  try {
    const { providers } = await (await fetch(API.config)).json();
    if (!providers.length) return;
    $("mwrap").hidden = false; provider = providers[0].key;
    const menu = $("mmenu"), tick = '<svg viewBox="0 0 24 24"><path d="m5 12 5 5 9-10"/></svg>';
    const draw = () => {
      $("mlabel").textContent = providers.find((p) => p.key === provider).label; menu.replaceChildren();
      providers.forEach((p) => {
        const o = el("button", "opt"); o.type = "button"; o.setAttribute("role", "option"); o.setAttribute("aria-selected", p.key === provider);
        o.append(el("span", null, p.label)); if (p.key === provider) o.insertAdjacentHTML("beforeend", tick);
        o.onclick = () => { provider = p.key; draw(); menu.hidden = true; $("msel").setAttribute("aria-expanded", "false"); }; menu.append(o);
      });
    };
    draw();
  } catch { /* retrieval still works without a provider list */ }
}
const toggle = (btn, menu) => btn.addEventListener("click", (e) => { e.stopPropagation(); const o = menu.hidden; closeMenus(); menu.hidden = !o; btn.setAttribute("aria-expanded", o); });
function closeMenus() { ["setmenu", "mmenu"].forEach((i) => ($(i).hidden = true)); ["setbtn", "msel"].forEach((i) => $(i).setAttribute("aria-expanded", "false")); }
toggle($("setbtn"), $("setmenu")); toggle($("msel"), $("mmenu"));
document.addEventListener("click", (e) => { if (!e.target.closest(".pop")) closeMenus(); if (!e.target.closest("#drawer,.vchip,.cite,.bm")) closeDrawer(); });
document.addEventListener("keydown", (e) => { if (e.key === "Escape") { closeMenus(); closeDrawer(); } });
$("dclose").onclick = closeDrawer;

const side = $("side"), menu = $("menu");
const closeMenu = () => { side.classList.remove("open"); menu.setAttribute("aria-expanded", "false"); };
menu.onclick = () => { const o = side.classList.toggle("open"); menu.setAttribute("aria-expanded", o); }; // phones and tablets only

/* Full screen button, top right corner. Hidden where the browser has no Fullscreen API (e.g. iPhone Safari). */
const fsBtn = $("fs"), fsRoot = document.documentElement;
const fsGet = () => document.fullscreenElement || document.webkitFullscreenElement;
if (!(fsRoot.requestFullscreen || fsRoot.webkitRequestFullscreen)) fsBtn.hidden = true;
const fsSync = () => {
  const on = !!fsGet(); fsBtn.setAttribute("aria-pressed", on);
  fsBtn.setAttribute("aria-label", on ? "Exit full screen" : "Enter full screen"); fsBtn.title = on ? "Exit full screen" : "Full screen";
};
fsBtn.onclick = async () => {
  try {
    if (fsGet()) await (document.exitFullscreen || document.webkitExitFullscreen).call(document);
    else await (fsRoot.requestFullscreen || fsRoot.webkitRequestFullscreen).call(fsRoot);
  } catch { /* the browser refused; nothing to do */ }
};
document.addEventListener("fullscreenchange", fsSync); document.addEventListener("webkitfullscreenchange", fsSync);
document.querySelectorAll("#nav button").forEach((b) => (b.onclick = () => { setView(b.dataset.v); closeMenu(); }));
$("new").onclick = newChat; hsearch.oninput = renderHist;

form.addEventListener("submit", (e) => { e.preventDefault(); if (busy) { ctl?.abort(); return; } const t = q.value; q.value = ""; grow(); ask(t); });
q.addEventListener("keydown", (e) => { if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); if (!busy) form.requestSubmit(); } });
const grow = () => { q.style.height = "auto"; q.style.height = Math.min(q.scrollHeight, 140) + "px"; };
q.addEventListener("input", grow);
$("k").oninput = (e) => ($("kval").textContent = e.target.value);

CARDS.forEach((c, i) => {
  const b = el("button", "tile"); b.type = "button"; b.style.setProperty("--im", `url(/img/${c.img}.webp)`); if (c.pos) b.style.setProperty("--ipos", c.pos); b.style.animationDelay = i * 70 + "ms";
  b.append(el("b", null, c.t), el("span", null, c.d));
  b.onclick = () => (c.act.startsWith("view:") ? setView(c.act.slice(5)) : ask(c.act));
  $("cards").append(b);
});

async function loadThinais() {
  const sel = $("thinaiFilter");
  if (!sel) return;
  try {
    const data = await (await fetch(API.thinais)).json();
    (data.thinais || []).forEach((t) => {
      const opt = el("option", null, `${t.label} (${t.count})`);
      opt.value = t.key;
      sel.append(opt);
    });
  } catch { /* thinai filter remains All Thinais */ }
}

renderHist(); loadProviders(); loadThinais();

/* ---------- 3D interaction: tilt + shine, pointer parallax, ink splash, quill dust ---------- */
if (matchMedia("(hover:hover) and (pointer:fine)").matches && !reduce) {
  const stage = document.querySelector(".stage");
  const TILT = { tile: 14, olai: 3.2, askw: 7 };
  const tiltOf = (t) => (t.classList.contains("tile") ? TILT.tile : t.classList.contains("olai") ? TILT.olai : TILT.askw);
  let lastDust = 0, lx = 0, ly = 0;
  const spawn = (cls, x, y, extra) => {
    const n = document.createElement("i"); n.className = cls; n.style.setProperty("--x", x + "px"); n.style.setProperty("--y", y + "px");
    if (extra) n.style.setProperty("--dx", extra + "px");
    document.body.append(n); n.addEventListener("animationend", () => n.remove());
  };
  document.addEventListener("pointermove", (e) => {
    const t = e.target.closest?.(".tile, .tilt");
    if (t) {
      const r = t.getBoundingClientRect(), x = (e.clientX - r.left) / r.width, y = (e.clientY - r.top) / r.height, m = tiltOf(t);
      t.style.setProperty("--ry", (x - .5) * m + "deg"); t.style.setProperty("--rx", (.5 - y) * m + "deg");
      t.style.setProperty("--mx", x * 100 + "%"); t.style.setProperty("--my", y * 100 + "%");
    }
    stage.style.setProperty("--px", (e.clientX / innerWidth - .5).toFixed(3)); stage.style.setProperty("--py", (e.clientY / innerHeight - .5).toFixed(3));
    const now = performance.now();
    if (now - lastDust > 55 && Math.hypot(e.clientX - lx, e.clientY - ly) > 16) {
      lastDust = now; lx = e.clientX; ly = e.clientY;
      spawn("dust", e.clientX, e.clientY, (Math.random() - .5) * 26);
    }
  });
  document.addEventListener("pointerout", (e) => {
    const t = e.target.closest?.(".tile, .tilt");
    if (t && !t.contains(e.relatedTarget)) { t.style.setProperty("--rx", "0deg"); t.style.setProperty("--ry", "0deg"); }
  });
  document.addEventListener("pointerdown", (e) => spawn("ink", e.clientX, e.clientY));
}

/* ---------- automated demo tour for video recording ---------- */
setupDemoTour({
  ask,
  newChat,
  setView,
  isBusy: () => busy,
  getLog: () => log,
  getComposerInput: () => q,
  grow,
});

