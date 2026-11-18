import { EXAMPLES, GREETING, GREETING_SUB, SCRIPT_LABELS, API, SCORE_DEFS, POET_KEYS, THANGLISH_KEYS, BOOKMARK_KEY } from "./config.js";

const $ = (id) => document.getElementById(id);
const log = $("log"), form = $("composer"), q = $("q"), sendBtn = $("send");
const reduce = matchMedia("(prefers-reduced-motion: reduce)").matches;
let provider = "auto", busy = false;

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
  bms = isBm(n) ? bms.filter((b) => String(b.n) !== String(n)) : [...bms, { n, title: v.title || "" }];
  saveBms(); renderSaved(); syncStars();
}
function syncStars() {
  document.querySelectorAll(".verse-leaf").forEach((d) => {
    const b = d.querySelector(".bm"), on = isBm(d.dataset.v);
    b.setAttribute("aria-pressed", on); b.textContent = on ? "★" : "☆";
  });
}
function renderSaved() {
  const ul = $("saved");
  ul.replaceChildren();
  if (!bms.length) { ul.append(el("li", "empty", "Tap ☆ on a verse to keep it here.")); return; }
  bms.forEach((b) => {
    const li = el("li");
    const open = el("button", "open", `Verse ${b.n}${b.title ? " · " + b.title : ""}`);
    open.type = "button"; open.onclick = () => { closeMenu(); send("verse " + b.n); };
    const rm = el("button", null, "✕");
    rm.type = "button"; rm.setAttribute("aria-label", "Remove bookmark");
    rm.onclick = () => { bms = bms.filter((y) => String(y.n) !== String(b.n)); saveBms(); renderSaved(); syncStars(); };
    li.append(open, rm); ul.append(li);
  });
}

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
  body.append(scoresBlock(v));
  d.append(body);
  return d;
}

/* ---------- chat ---------- */
async function send(text) {
  text = text.trim();
  if (!text || busy) return;
  setBusy(true);
  log.querySelector(".intro")?.remove();

  const wrap = el("section", "answer"), ask = el("div", "ask");
  ask.append(el("small", null, "Your question"), document.createTextNode(text));
  wrap.append(ask); log.append(wrap); scrollDown();
  wrap.addEventListener("click", (e) => {
    const c = e.target.closest(".cite");
    if (!c) return;
    const d = wrap.querySelector(`.verse-leaf[data-v="${c.dataset.v}"]`);
    if (!d) return;
    d.open = true; d.scrollIntoView({ behavior: reduce ? "auto" : "smooth", block: "center" });
    d.classList.remove("flash"); void d.offsetWidth; d.classList.add("flash");
  });

  let an = null, tx = null, st = null, raw = "";
  try {
    const res = await fetch(API.chat, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message: text, provider, top_k: +$("k").value }),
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

        if (ev.type === "meta") wrap.append(renderMeta(ev.meta));
        else if (ev.type === "results") {
          ev.results.forEach((v, n) => wrap.append(card(v, n === 0)));
          syncStars();
          an = el("div", "analysis"); an.append(el("div", "alabel", "Grounded answer"));
          tx = el("div", "text"); st = el("i", "stylus"); st.setAttribute("aria-hidden", "true");
          tx.append(st); an.append(tx); wrap.append(an);
        }
        else if (ev.type === "token" && tx) {
          /* One span per real streamed chunk, inserted the moment it arrives. */
          raw += ev.text;
          tx.insertBefore(el("span", reduce ? "" : "tok", ev.text), st);
        }
        else if (ev.type === "notice") {
          if (ev.kind === "retrieval_only" && an) { an.remove(); an = tx = st = null; }
          wrap.append(el("p", "note", ev.text));
        }
        else if (ev.type === "error") wrap.append(el("div", "warn", "⚠️ " + ev.text));
        if (follow) scrollDown();
      }
    }
  } catch (err) {
    wrap.append(el("div", "warn", "⚠️ Could not reach the server: " + err.message));
  } finally {
    if (tx) { if (raw) { tx.classList.add("done"); tx.innerHTML = mdFinal(raw); } else an.remove(); } // stylus stops with the stream
    setBusy(false);
    q.focus();
  }
}

function setBusy(v) {
  busy = v; sendBtn.disabled = v;
  log.setAttribute("aria-busy", v);
  document.querySelectorAll(".example").forEach((b) => (b.disabled = v));
}

/* ---------- init ---------- */
function greet() {
  log.replaceChildren();
  const d = el("div", "intro", GREETING);
  d.append(el("small", null, GREETING_SUB));
  log.append(d);
}
async function loadProviders() {
  try {
    const { providers } = await (await fetch(API.config)).json();
    if (!providers.length) return;
    const box = $("models"); box.hidden = false;
    providers.forEach((p, i) => {
      const b = el("button", "chip", p.label);
      b.type = "button"; b.setAttribute("role", "radio"); b.setAttribute("aria-checked", i === 0);
      b.onclick = () => { provider = p.key; box.querySelectorAll(".chip").forEach((c) => c.setAttribute("aria-checked", c === b)); };
      box.append(b);
    });
    provider = providers[0].key;
  } catch { /* retrieval still works without provider chips */ }
}

const side = $("side"), menu = $("menu");
const closeMenu = () => { side.classList.remove("open"); menu.setAttribute("aria-expanded", "false"); };
menu.onclick = () => {
  if (matchMedia("(min-width:901px)").matches) { const w = $("app").classList.toggle("wide"); menu.setAttribute("aria-expanded", !w); return; } // desktop: widen the reading area
  const o = side.classList.toggle("open"); menu.setAttribute("aria-expanded", o);                                                          // mobile: drawer
};

form.addEventListener("submit", (e) => { e.preventDefault(); const t = q.value; q.value = ""; grow(); send(t); });
q.addEventListener("keydown", (e) => { if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); form.requestSubmit(); } });
const grow = () => { q.style.height = "auto"; q.style.height = Math.min(q.scrollHeight, 130) + "px"; };
q.addEventListener("input", grow);
$("k").oninput = (e) => ($("kval").textContent = e.target.value);

EXAMPLES.forEach((t) => {
  const b = el("button", "example", t);
  b.type = "button"; b.onclick = () => { closeMenu(); send(t); };
  $("examples").append(b);
});

greet(); renderSaved(); loadProviders();
setTimeout(() => $("olai").classList.add("open"), 80); // manuscript opening
