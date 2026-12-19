/* ChronoRAG web app: UI, storage, uploads and views. The RAG engine lives in engine.js. */
{
const C = window.ChronoRAG;
const $ = s => document.querySelector(s), $$ = s => [...document.querySelectorAll(s)];
const esc = s => String(s ?? "").replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const use = n => (window.claude && window.claude.use) ? window.claude.use(n).catch(() => null) : Promise.resolve(null);
const LS = { get(k, d) { try { const v = localStorage.getItem(k); return v ? JSON.parse(v) : d; } catch { return d; } },
             set(k, v) { try { localStorage.setItem(k, JSON.stringify(v)); } catch {} } };
const uid = p => p + "-" + Date.now().toString(36) + Math.random().toString(36).slice(2, 7);
const withTimeout = (p, ms) => Promise.race([p, new Promise((_, r) => setTimeout(() => r(new Error("timeout")), ms))]);

const S = {
  samples: [], gold: [], items: [], includeSamples: true, mode: "claude",
  today: C.todayISO(), pinned: null, engine: null, sample: null, last: null,
  history: LS.get("chronorag.history", []), buildErrors: [], replaced: new Set(),
};
const EXAMPLES = [
  "Could I fly business class on a 9-hour flight in November 2024?",
  "How long is parental leave?",
  "What was the meal per diem in March 2023?",
  "What changed in the hotel cap between 2023 and August 2025?",
  "How many days do I have to submit an expense report as of June 2024?",
];

/* ---------------------------------------------------------- storage */
const store = {
  kind: "browser", db: null, col: null,
  async init() {
    const [db, user] = await Promise.all([use("db"), use("user")]);
    if (db && user) {
      try {
        const id = await user.id();
        if (id) { this.db = db; this.col = "data/users/" + id; this.kind = "account"; }
      } catch {}
    }
  },
  async load() {
    if (this.db) {
      const snap = await withTimeout(this.db.collection(this.col).get(), 10000);
      return snap.docs.map(d => ({ ...d.data(), id: d.id || d.data().id }));
    }
    return LS.get("chronorag.items", []);
  },
  async put(item) {
    if (this.db) await this.db.doc(this.col + "/" + item.id).set(item);
    else { const all = LS.get("chronorag.items", []).filter(x => x.id !== item.id); all.push(item); LS.set("chronorag.items", all); }
  },
  async del(id) {
    if (this.db) await this.db.doc(this.col + "/" + id).delete();
    else LS.set("chronorag.items", LS.get("chronorag.items", []).filter(x => x.id !== id));
  },
};
const userDocs = () => S.items.filter(x => x.kind === "doc");
const userTests = () => S.items.filter(x => x.kind === "test");
async function saveItem(item) {
  S.items = S.items.filter(x => x.id !== item.id).concat(item);
  try { await store.put(item); } catch (e) { toast("Couldn't save: " + (e.message || e)); }
}
async function deleteItem(id) {
  S.items = S.items.filter(x => x.id !== id);
  try { await store.del(id); } catch (e) { toast("Couldn't delete: " + (e.message || e)); }
}
function saveSettings() {
  saveItem({ id: "settings", kind: "settings", includeSamples: S.includeSamples, mode: S.mode, updated: Date.now() });
}

/* ---------------------------------------------------------- engine */
function rebuild() {
  const parsed = [], errors = [], byKey = new Map();
  S.replaced = new Set();
  const add = (raw, name, origin, id) => {
    try {
      const d = C.parseDocument(raw, name); d.origin = origin; d.itemId = id;
      const k = d.doc_id + "@" + d.version;
      if (byKey.has(k)) {
        const prev = byKey.get(k);
        if (prev.origin === "sample" && origin === "yours") { S.replaced.add(prev.source); parsed.splice(parsed.indexOf(prev), 1); }
        else { errors.push(`${name}: version ${d.version} of '${d.doc_id}' already exists (${prev.source}); skipped.`); return; }
      }
      byKey.set(k, d); parsed.push(d);
    } catch (e) { errors.push(e.message); }
  };
  if (S.includeSamples) for (const f of S.samples) add(f.raw, f.name, "sample", null);
  for (const it of userDocs()) add(it.raw, it.name, "yours", it.id);
  try { S.engine = new C.Engine(parsed); } catch (e) { errors.push(e.message); S.engine = new C.Engine([]); }
  S.engine.docs = parsed;
  S.buildErrors = errors;
  renderStrip(); renderLibrary(); fillTimelinePickers();
  $("#store").textContent = `${parsed.length} documents · ` + (store.kind === "account" ? "saved to your account" : "saved in this browser only");
}

/* ---------------------------------------------------------- utils */
const days = iso => Date.parse(iso) / 864e5;
function toast(msg) {
  let t = $("#toast");
  if (!t) { t = document.createElement("div"); t.id = "toast"; t.style.cssText = "position:fixed;left:50%;bottom:92px;transform:translateX(-50%);background:var(--ink);color:var(--bg);padding:10px 16px;border-radius:6px;font-size:14px;z-index:50;max-width:90vw"; document.body.append(t); }
  t.textContent = msg; t.hidden = false; clearTimeout(t._h); t._h = setTimeout(() => (t.hidden = true), 3500);
}
function statusPill(s) { return s === "overridden" ? '<span class="pill red">overridden</span>' : s === "conflicting" ? '<span class="pill amb">conflicting</span>' : `<span class="pill">${esc(s)}</span>`; }
function wordDiff(a, b) {
  const A = a.split(/(\s+)/), B = b.split(/(\s+)/), ops = C.lineDiff(A, B);
  let left = "", right = "";
  for (const [o, w] of ops) {
    if (o === "=") { left += esc(w); right += esc(w); }
    else if (o === "-") left += /^\s+$/.test(w) ? esc(w) : `<del>${esc(w)}</del>`;
    else right += /^\s+$/.test(w) ? esc(w) : `<ins>${esc(w)}</ins>`;
  }
  return [left, right];
}
// pair removed/added lines and diff them word by word
function pairOps(ops) {
  const out = [];
  for (let i = 0; i < ops.length; i++) {
    if (ops[i][0] === "-" && ops[i + 1] && ops[i + 1][0] === "+") { const [l, r] = wordDiff(ops[i][1], ops[i + 1][1]); out.push({ old: l, neu: r }); i++; }
    else if (ops[i][0] === "-") out.push({ old: `<del>${esc(ops[i][1])}</del>`, neu: null });
    else if (ops[i][0] === "+") out.push({ old: null, neu: `<ins>${esc(ops[i][1])}</ins>` });
    else out.push({ old: esc(ops[i][1]), neu: esc(ops[i][1]), same: true });
  }
  return out;
}
const rangeHTML = c => `<span class="nowrap">${esc(c.valid_from)}</span> → <span class="nowrap">${esc(c.valid_to || "present")}</span>`;
function citeHTML(text) { return esc(text).replace(/\[(C\d+)\]/g, (_, l) => `<button type="button" class="cite" data-c="${l}">${l}</button>`); }

/* ---------------------------------------------------------- strip */
function stripRange() {
  const ch = S.engine.chunks;
  if (!ch.length) return null;
  let s = ch.reduce((m, c) => (c.valid_from < m ? c.valid_from : m), "9999");
  let e = [S.today, ...ch.map(c => c.valid_from), ...ch.map(c => c.valid_to).filter(Boolean)].reduce((m, x) => (x > m ? x : m), S.today);
  s = s.slice(0, 4) + "-01-01"; e = C.addDays(e, 90);
  return [s, e];
}
function renderStrip(marks) {
  const g = $("#tlGrid"), r = stripRange();
  if (!r) { g.innerHTML = '<p class="mut small">No documents yet. Add some in the Library.</p>'; return; }
  const [s, e] = r, span = days(e) - days(s), pos = d => Math.max(0, Math.min(100, (days(d) - days(s)) / span * 100));
  const groups = new Map();
  for (const d of [...S.engine.docs].sort((a, b) => a.effective.localeCompare(b.effective))) {
    if (!groups.has(d.doc_id)) groups.set(d.doc_id, []); groups.get(d.doc_id).push(d);
  }
  const rows = [];
  for (const [id, vs] of groups) {
    vs.sort((a, b) => a.effective.localeCompare(b.effective));
    const segs = vs.map((d, i) => {
      let to = i + 1 < vs.length ? C.addDays(vs[i + 1].effective, -1) : (d.expires || e);
      if (d.expires && d.expires < to) to = d.expires;
      const l = pos(d.effective), w = Math.max(0.8, pos(to) - l);
      const cls = d.amends.length ? "am" : d.doc_type === "handbook" ? "hb" : "";
      return `<button type="button" class="seg2 ${cls}" style="left:${l}%;width:${w}%" data-doc="${esc(id)}" title="${esc(d.title)} v${d.version}: ${d.effective} → ${to === e && !d.expires && i + 1 === vs.length ? "present" : to}">v${d.version}</button>`;
    }).join("");
    rows.push(`<div class="tlrow"><div class="tlname" title="${esc(vs[0].title)}">${esc(vs[vs.length - 1].title)}</div><div class="track" data-s="${s}" data-span="${span}">${segs}</div></div>`);
  }
  const y0 = +s.slice(0, 4), y1 = +e.slice(0, 4), ticks = [];
  for (let y = y0; y <= y1; y++) { const p = pos(`${y}-01-01`); if (p <= 97) ticks.push(`<span style="left:${p}%">${y}</span>`); }
  const ms = marks || [{ d: S.pinned || S.today, label: S.pinned ? "pinned " + S.pinned : "today" }];
  const cur = ms.map((m, i) => `<div class="cursor ${i ? "b2" : ""}" data-p="${pos(m.d)}"><b>${esc(m.label)}</b></div>`).join("");
  g.innerHTML = rows.join("") + `<div class="axis">${ticks.join("")}</div>` + cur;
  placeCursors();
}
function placeCursors() {
  const track = $("#tlGrid .track"); if (!track) return;
  const g = $("#tlGrid").getBoundingClientRect(), t = track.getBoundingClientRect();
  for (const c of $$("#tlGrid .cursor")) {
    const x = (t.left - g.left) + (+c.dataset.p / 100) * t.width;
    c.style.left = x + "px";
    const lab = c.querySelector("b"); lab.style.left = ""; lab.style.right = "";
    if (+c.dataset.p > 70) { lab.style.right = "4px"; lab.style.left = "auto"; }
  }
}
const ro = new ResizeObserver(placeCursors); ro.observe($("#tlGrid"));
$("#tlGrid").addEventListener("click", ev => {
  const seg = ev.target.closest(".seg2");
  const track = ev.target.closest(".track"); if (!track) return;
  const rect = track.getBoundingClientRect();
  const frac = (ev.clientX - rect.left) / rect.width;
  const d = C.addDays(track.dataset.s, Math.round(frac * +track.dataset.span));
  if (seg && ev.detail === 2) { location.hash = "timeline"; return; }
  setPin(d > S.today ? S.today : d);
});

function setPin(d) {
  S.pinned = d || null;
  $("#pin").value = d || ""; $("#unpin").classList.toggle("hide", !d);
  renderStrip();
}
$("#pin").addEventListener("change", e => setPin(e.target.value || null));
$("#unpin").addEventListener("click", () => setPin(null));
$("#today").value = S.today;
$("#today").addEventListener("change", e => { if (C.isISO(e.target.value)) { S.today = e.target.value; renderStrip(); } });
$("#modeSeg").addEventListener("click", e => {
  const b = e.target.closest("button"); if (!b || b.disabled) return;
  S.mode = b.dataset.m; paintMode(); saveSettings();
});
function paintMode() {
  for (const b of $$("#modeSeg button")) b.setAttribute("aria-pressed", String(b.dataset.m === S.mode));
}

/* ---------------------------------------------------------- examples & history */
function renderChips() {
  const hist = S.history.filter(h => !EXAMPLES.includes(h)).slice(0, 3);
  $("#examples").innerHTML = [...EXAMPLES, ...hist].map(q => `<button type="button" class="chip">${esc(q)}</button>`).join("");
}
$("#examples").addEventListener("click", e => { const c = e.target.closest(".chip"); if (c) { $("#q").value = c.textContent; ask(c.textContent); } });
$("#askForm").addEventListener("submit", e => { e.preventDefault(); const q = $("#q").value.trim(); if (q.length > 2) ask(q); });

/* ---------------------------------------------------------- ask */
let abortCtl = null;
async function ask(q) {
  if (!S.engine || !S.engine.chunks.length) { $("#out").innerHTML = '<p class="empty">There are no documents to search. Add some in the Library, or turn the sample documents back on.</p>'; return; }
  S.history = [q, ...S.history.filter(h => h !== q)].slice(0, 8); LS.set("chronorag.history", S.history); renderChips();
  const prep = S.engine.prepare(q, { today: S.today, asOf: S.pinned });
  const marks = prep.tq.mode === "diff" ? [{ d: prep.tq.compare[0], label: prep.tq.compare[0] }, { d: prep.tq.compare[1], label: prep.tq.compare[1] }]
    : [{ d: prep.tq.as_of, label: "as of " + prep.tq.as_of }];
  renderStrip(marks);
  const useClaude = S.mode === "claude" && S.sample && prep.tq.mode !== "diff" && prep.blocks.length;
  if (!useClaude) { const a = S.engine.answerExtractive(prep); renderResult(prep, a); recordChat(prep, a); return; }
  renderResult(prep, null);
  if (abortCtl) abortCtl.abort();
  abortCtl = new AbortController();
  const el = $("#answer");
  el.classList.add("wait"); el.textContent = "Claude is reading the sources…";
  $("#askBtn").disabled = true;
  const prompt = `${C.SYSTEM_PROMPT}\n\n${C.renderContext(prep.gi)}\n\nQuestion: ${q}`;
  try {
    const res = await S.sample(prompt, {
      signal: abortCtl.signal, modelTier: "default",
      onText: ({ text }) => { if (text) { el.classList.remove("wait"); el.textContent = text; } },
    });
    const text = (res.text || "").trim();
    const a = { ...prep, answer: text, verification: C.verify(text, prep.blocks), generator: "Claude" };
    renderResult(prep, a); recordChat(prep, a);
  } catch (err) {
    if (err && err.name === "AbortError") return;
    const fb = S.engine.answerExtractive(prep);
    fb.generator = "instant (Claude unavailable)";
    if (err && err.code === "not_granted") { S.sample = null; disableClaude(); }
    renderResult(prep, fb, err && err.code === "rate_limited" ? "Claude is busy right now, so this is the instant answer." : "Claude couldn't answer, so this is the instant answer.");
    recordChat(prep, fb);
  } finally { $("#askBtn").disabled = false; }
}

function renderResult(prep, ans, notice) {
  const tq = prep.tq;
  const meta = `<div class="meta"><span class="pill">${tq.mode === "diff" ? "comparison" : "point in time"}</span><span>${esc(tq.description)}</span>${ans ? `<span>· answered by ${esc(ans.generator)}</span>` : ""}</div>`;
  const answer = `<p class="answer" id="answer">${ans ? citeHTML(ans.answer) : ""}</p>`;
  const notes = [];
  if (notice) notes.push(`<div class="note sl">${esc(notice)}</div>`);
  for (const b of prep.blocks.filter(b => b.status === "overridden"))
    notes.push(`<div class="note red"><b>Overridden on this date</b>${esc(b.chunk.doc_title)} §${esc(b.chunk.section)} [${b.label}] was ${esc(b.note)}.</div>`);
  for (const c of prep.conflicts) notes.push(`<div class="note amb"><b>Documents disagree</b>${esc(C.describeConflict(c))}</div>`);
  for (const w of prep.warnings) notes.push(`<div class="note sl"><b>Changed during this period</b>${esc(w)}</div>`);

  let diffs = "";
  if (prep.diffs && prep.diffs.length) diffs = `<div class="panel"><h3>What changed</h3>${prep.diffs.map(renderDiff).join("")}</div>`;

  const ver = ans ? renderVerification(ans.verification) : `<div class="panel"><h3>Citation check</h3><p class="mut small">Runs when the answer is finished.</p></div>`;
  const prompt = prep.gi ? `<details class="panel"><summary>Show exactly what Claude is given</summary><pre class="small" style="white-space:pre-wrap">${esc(C.SYSTEM_PROMPT + "\n\n" + C.renderContext(prep.gi))}</pre></details>` : "";
  const card = b => {
    const c = b.chunk;
    return `<article class="src ${b.status}" id="src-${b.label}"><header><span class="lab">${b.label}</span><span class="t">${esc(c.doc_title)} v${c.version}</span>${statusPill(b.status)}</header>
      <div class="rng">§${esc(c.section)} ${esc(c.heading)} · in force ${rangeHTML(c)} · authority ${c.authority}</div>
      ${b.note && b.status !== "in force" ? `<div class="small" style="margin-top:4px">${esc(b.note)}</div>` : ""}
      <p>${esc(c.text)}</p></article>`;
  };
  const citedSet = new Set(ans ? [...ans.answer.matchAll(/\[(C\d+)\]/g)].map(m => m[1]) : prep.blocks.map(b => b.label));
  const shown = prep.blocks.filter(b => citedSet.has(b.label) || b.status !== "in force");
  const rest = prep.blocks.filter(b => !shown.includes(b));
  const sources = !prep.blocks.length ? '<p class="mut">No document was in force on that date.</p>'
    : shown.map(card).join("") + (rest.length ? `<details><summary>Also retrieved, not used (${rest.length})</summary>${rest.map(card).join("")}</details>` : "");
  $("#out").innerHTML = `<div class="rgrid"><div>${meta}${answer}${notes.join("")}${diffs}${ver}${prompt}</div>
    <aside><h3 style="font-size:19px;margin-bottom:10px">Sources</h3>${sources}</aside></div>`;
}
function renderVerification(v) {
  const label = { supported: '<span class="pill">supported</span>', framing: '<span class="pill mut">framing</span>', uncited: '<span class="pill amb">uncited</span>', unsupported: '<span class="pill red">unsupported</span>', "bad-citation": '<span class="pill red">bad citation</span>' };
  const rows = v.checks.map(c => `<div class="vrow"><div>${label[c.status] || esc(c.status)}</div><div>${esc(c.sentence.length > 180 ? c.sentence.slice(0, 180) + "…" : c.sentence)}${c.missing.length ? `<div class="small" style="color:var(--red)">Numbers not found in the cited source: ${esc(c.missing.join(", "))}</div>` : ""}</div></div>`).join("");
  return `<div class="panel"><h3>Citation check: ${v.ok ? "every sentence is backed by its sources" : "some sentences need attention"}</h3>${rows}</div>`;
}
function renderDiff(d) {
  const pairs = d.ops.length ? pairOps(d.ops) : null;
  const col = (c, side) => c ? `<div><div class="small"><b>v${c.version}</b> <span class="mut">${rangeHTML(c)}</span></div>${
    pairs ? pairs.filter(p => p[side] != null).map(p => `<div class="dl">${p[side]}</div>`).join("") : `<div class="dl">${esc(c.text)}</div>`}</div>` : `<div class="mut small">Not in force</div>`;
  return `<div class="diff"><b>${esc(d.title)}</b>${d.changes.map(c => `<div class="big">${esc(c)}</div>`).join("")}
    <div class="dcols">${col(d.before, "old")}${col(d.after, "neu")}</div></div>`;
}
$("#out").addEventListener("click", e => {
  const b = e.target.closest(".cite"); if (!b) return;
  const el = $("#src-" + b.dataset.c); if (!el) return;
  el.scrollIntoView({ behavior: "smooth", block: "center" });
  el.classList.add("flash"); setTimeout(() => el.classList.remove("flash"), 1400);
});

/* ---------------------------------------------------------- history */
const HIST_MAX = 200;
const chats = () => S.items.filter(x => x.kind === "chat").sort((a, b) => b.created - a.created);
const corpusPrint = () => S.engine.docs.map(d => d.doc_id + "@" + d.version).sort().join(",");
function recordChat(prep, ans) {
  const item = { id: uid("chat"), kind: "chat", q: prep.tq.question, answer: ans.answer, asOf: prep.tq.as_of,
    desc: prep.tq.description, mode: prep.tq.mode, generator: ans.generator, today: S.today, pinned: S.pinned,
    ok: !!(ans.verification && ans.verification.ok), conflicts: prep.conflicts.length, corpus: corpusPrint(), created: Date.now() };
  saveItem(item);
  for (const old of chats().slice(HIST_MAX)) deleteItem(old.id);
  paintHistCount();
  if (!$("#v-history").classList.contains("hide")) renderHistory();
}
function paintHistCount() { const n = chats().length; $("#histCount").textContent = n ? `(${n})` : ""; }
function dayLabel(ms) {
  const d = new Date(ms), t = new Date(), y = new Date(); y.setDate(t.getDate() - 1);
  const same = (a, b) => a.toDateString() === b.toDateString();
  return same(d, t) ? "Today" : same(d, y) ? "Yesterday" : d.toLocaleDateString(undefined, { day: "numeric", month: "long", year: "numeric" });
}
function renderHistory() {
  const term = $("#hSearch").value.trim().toLowerCase();
  const list = chats().filter(c => !term || (c.q + " " + c.answer).toLowerCase().includes(term));
  $("#hClear").disabled = !chats().length;
  if (!list.length) { $("#hOut").innerHTML = `<p class="empty">${chats().length ? "Nothing matches that search." : "No questions yet. Anything you ask on the Ask page will be saved here."}</p>`; return; }
  let html = "", last = "";
  for (const c of list) {
    const day = dayLabel(c.created);
    if (day !== last) { html += `<div class="hday">${esc(day)}</div>`; last = day; }
    const time = new Date(c.created).toLocaleTimeString(undefined, { hour: "numeric", minute: "2-digit" });
    const ex = c.answer.replace(/\s*\[C\d+\]/g, "");
    html += `<div class="hitem" data-id="${esc(c.id)}"><div>
      <button type="button" class="hq" data-h="open">${esc(c.q)}</button>
      <div class="ha">${esc(ex.length > 220 ? ex.slice(0, 220) + "…" : ex)}</div>
      <div class="hm"><span>${esc(time)}</span><span>· ${c.mode === "diff" ? "comparison" : "as of " + esc(c.asOf)}</span><span>· ${esc(c.generator)}</span>
      ${c.ok ? '<span class="pill">verified</span>' : '<span class="pill amb">check citations</span>'}${c.conflicts ? `<span class="pill amb">${c.conflicts} conflict${c.conflicts > 1 ? "s" : ""}</span>` : ""}</div></div>
      <div class="acts"><button class="btn sm" data-h="open">Open</button><button class="btn sm" data-h="again">Ask again</button><button class="btn sm" data-h="del">Delete</button></div></div>`;
  }
  $("#hOut").innerHTML = html;
}
$("#hSearch").addEventListener("input", renderHistory);
$("#hOut").addEventListener("click", async e => {
  const b = e.target.closest("[data-h]"); if (!b) return;
  const c = S.items.find(x => x.id === b.closest(".hitem").dataset.id); if (!c) return;
  if (b.dataset.h === "del") { await deleteItem(c.id); paintHistCount(); renderHistory(); return; }
  S.today = c.today || S.today; $("#today").value = S.today; setPin(c.pinned || null);
  $("#q").value = c.q; location.hash = "ask";
  if (b.dataset.h === "again") { ask(c.q); return; }
  const prep = S.engine.prepare(c.q, { today: S.today, asOf: S.pinned });
  renderStrip(prep.tq.mode === "diff" ? [{ d: prep.tq.compare[0], label: prep.tq.compare[0] }, { d: prep.tq.compare[1], label: prep.tq.compare[1] }] : [{ d: prep.tq.as_of, label: "as of " + prep.tq.as_of }]);
  const ans = { ...prep, answer: c.answer, verification: C.verify(c.answer, prep.blocks), generator: c.generator + " · saved " + dayLabel(c.created).toLowerCase() };
  renderResult(prep, ans, c.corpus && c.corpus !== corpusPrint() ? "Your documents have changed since this answer was saved, so its citations may point to different sources now. Use “Ask again” for a fresh answer." : "");
  scrollTo({ top: 0 });
});
$("#hClear").addEventListener("click", async () => {
  const b = $("#hClear");
  if (!b.dataset.confirm) { b.dataset.confirm = "1"; b.textContent = "Confirm: delete all"; b.style.color = "var(--red)"; setTimeout(() => { delete b.dataset.confirm; b.textContent = "Clear history"; b.style.color = ""; }, 4000); return; }
  delete b.dataset.confirm; b.textContent = "Clear history"; b.style.color = "";
  for (const c of chats()) await deleteItem(c.id);
  S.history = []; LS.set("chronorag.history", []); renderChips(); paintHistCount(); renderHistory();
});

/* ---------------------------------------------------------- timeline view */
function fillTimelinePickers() {
  const sel = $("#tlDoc"), keep = sel.value;
  const ids = [...new Set(S.engine.docs.filter(d => !d.amends.length).map(d => d.doc_id))];
  const title = id => { const vs = S.engine.docs.filter(d => d.doc_id === id); return vs[vs.length - 1].title; };
  sel.innerHTML = ids.map(id => `<option value="${esc(id)}">${esc(title(id))}</option>`).join("");
  if (ids.includes(keep)) sel.value = keep;
  fillSections();
}
function fillSections() {
  const id = $("#tlDoc").value, sel = $("#tlSec"), keep = sel.value;
  const keys = [...S.engine.timeline.byKey.keys()].filter(k => k.startsWith(id + "#"));
  const head = k => { const h = S.engine.timeline.history(k); return h[h.length - 1]; };
  keys.sort((a, b) => a.split("#")[1].localeCompare(b.split("#")[1], undefined, { numeric: true }));
  sel.innerHTML = keys.map(k => { const c = head(k); return `<option value="${esc(k)}">§${esc(c.section)} ${esc(c.heading)}</option>`; }).join("");
  if (keys.includes(keep)) sel.value = keep;
  renderTimeline();
}
function renderTimeline() {
  const key = $("#tlSec").value, out = $("#tlOut");
  if (!key) { out.innerHTML = '<p class="mut">No sections yet.</p>'; return; }
  const hist = S.engine.timeline.history(key).filter((c, i, a) => a.findIndex(x => x.version === c.version) === i);
  const full = v => S.engine.timeline.history(key).filter(c => c.version === v).map(c => c.text).join("\n\n");
  const amd = S.engine.timeline.amendmentsFor(key);
  const items = hist.map(c => ({ kind: "v", c, d: c.valid_from })).concat(amd.map(a => ({ kind: "a", c: a, d: a.valid_from })))
    .sort((a, b) => a.d.localeCompare(b.d));
  let prev = null;
  out.innerHTML = items.map(it => {
    const c = it.c;
    if (it.kind === "a") return `<div class="ver amd"><div class="when"><b>Amended</b><span class="small">${rangeHTML(c)}</span></div><div><div class="small"><b>${esc(c.doc_title)}</b> temporarily overrides this section.</div><p style="margin:6px 0 0">${esc(c.text)}</p></div></div>`;
    const now = C.isValidOn(c, S.today);
    const lines = full(c.version).split("\n").map(s => s.trim()).filter(Boolean);
    let body;
    if (prev) {
      body = pairOps(C.lineDiff(prev, lines)).map(p => p.same ? `<div class="dl">${p.neu}</div>`
        : p.neu == null ? `<div class="dl">${p.old}</div>` : `<div class="dl">${p.neu}</div>${p.old != null ? `<div class="dl small mut">was: ${p.old}</div>` : ""}`).join("");
    } else body = lines.map(l => `<div class="dl">${esc(l)}</div>`).join("");
    prev = lines;
    return `<div class="ver ${now ? "now" : ""}"><div class="when"><b>v${c.version}</b><span class="small">${rangeHTML(c)}</span>${now ? '<div><span class="pill">in force today</span></div>' : ""}</div><div>${body}</div></div>`;
  }).join("") + `<p class="mut small" style="margin-top:14px">Highlighted words are new in that version; struck-through words were removed.</p>`;
}
$("#tlDoc").addEventListener("change", fillSections);
$("#tlSec").addEventListener("change", renderTimeline);
$("#tlAsk").addEventListener("click", () => {
  const key = $("#tlSec").value; if (!key) return;
  const c = S.engine.timeline.history(key).pop();
  $("#q").value = `What does ${c.doc_title} say about ${c.heading.toLowerCase()}?`;
  location.hash = "ask"; ask($("#q").value);
});

/* ---------------------------------------------------------- library */
function renderLibrary() {
  $("#incSamples").checked = S.includeSamples;
  $("#libErrs").innerHTML = S.buildErrors.length ? `<div class="errs"><b>Some files couldn't be used</b><ul style="margin:6px 0 0;padding-left:18px">${S.buildErrors.map(e => `<li>${esc(e)}</li>`).join("")}</ul></div>` : "";
  const groups = new Map();
  for (const d of S.engine.docs) { if (!groups.has(d.doc_id)) groups.set(d.doc_id, []); groups.get(d.doc_id).push(d); }
  if (!groups.size) { $("#libOut").innerHTML = '<p class="empty">No documents yet. Create one or upload files to get started.</p>'; return; }
  const chunks = S.engine.chunks;
  $("#libOut").innerHTML = [...groups].map(([id, vs]) => {
    vs.sort((a, b) => a.version - b.version);
    const latest = vs[vs.length - 1];
    const lines = vs.map(d => {
      const c = chunks.find(x => x.doc_id === d.doc_id && x.version === d.version);
      const range = c ? C.validity(c) : d.effective + " →";
      const now = c && C.isValidOn(c, S.today);
      const tags = [d.origin === "sample" ? '<span class="pill mut">sample</span>' : '<span class="pill">yours</span>', now ? '<span class="pill">in force</span>' : "",
        d.amends.length ? `<span class="pill amb">amends ${esc(d.amends.join(", "))}</span>` : ""].join(" ");
      const ref = d.origin === "sample" ? `data-sample="${esc(d.source)}"` : `data-item="${esc(d.itemId)}"`;
      return `<div class="vline"><b>v${d.version}</b><div>${esc(range)} · ${esc(d.doc_type)} · authority ${d.authority} ${tags}<div class="mut small">${esc(d.source)}</div></div>
        <div class="acts"><button class="btn sm" data-act="edit" ${ref}>${d.origin === "sample" ? "View / copy" : "Edit"}</button><button class="btn sm" data-act="copy" ${ref}>Copy text</button>${d.origin === "yours" ? `<button class="btn sm" data-act="del" ${ref}>Delete</button>` : ""}</div></div>`;
    }).join("");
    return `<section class="dgroup"><header><div><h3>${esc(latest.title)}</h3><span class="mut small">${esc(id)} · ${vs.length} version${vs.length > 1 ? "s" : ""}</span></div>
      <button class="btn sm" data-act="newver" data-doc="${esc(id)}">Add new version</button></header>${lines}</section>`;
  }).join("") + (S.replaced.size ? `<p class="mut small">Your copies replace these samples: ${esc([...S.replaced].join(", "))}.</p>` : "");
}
const rawOf = el => el.dataset.sample ? (S.samples.find(f => f.name === el.dataset.sample) || {}).raw : (S.items.find(x => x.id === el.dataset.item) || {}).raw;
$("#libOut").addEventListener("click", async e => {
  const b = e.target.closest("button[data-act]"); if (!b) return;
  const act = b.dataset.act;
  if (act === "edit") openEditor({ raw: rawOf(b), itemId: b.dataset.item || null, readonlySample: !!b.dataset.sample });
  if (act === "copy") { try { await navigator.clipboard.writeText(rawOf(b)); toast("Copied the document as Markdown"); } catch { toast("Copy isn't allowed here"); } }
  if (act === "newver") {
    const vs = S.engine.docs.filter(d => d.doc_id === b.dataset.doc).sort((a, c) => a.version - c.version), last = vs[vs.length - 1];
    openEditor({ meta: { doc_id: last.doc_id, title: last.title, version: last.version + 1, effective: S.today, type: last.doc_type, authority: last.authority, amends: last.amends.join(", "), expires: "" }, body: last.body.trim(), heading: "New version of " + last.title });
  }
  if (act === "del") {
    if (b.dataset.confirm) { await deleteItem(b.dataset.item); rebuild(); toast("Deleted"); }
    else { b.dataset.confirm = "1"; b.textContent = "Confirm delete"; b.style.color = "var(--red)"; setTimeout(() => { if (b.isConnected) { delete b.dataset.confirm; b.textContent = "Delete"; b.style.color = ""; } }, 4000); }
  }
});
$("#incSamples").addEventListener("change", e => { S.includeSamples = e.target.checked; saveSettings(); rebuild(); });
$("#newDoc").addEventListener("click", () => openEditor({ meta: { version: 1, effective: S.today, type: "policy", authority: 3 }, body: "", heading: "New document" }));

/* ---------------------------------------------------------- editor */
let edState = null;
const F = ["doc_id", "title", "version", "effective", "type", "authority", "amends", "expires"];
function splitRaw(raw) {
  try {
    const d = C.parseDocument(raw, "doc");
    return { meta: { doc_id: d.doc_id, title: d.title, version: d.version, effective: d.effective, type: d.doc_type, authority: d.authority, amends: d.amends.join(", "), expires: d.expires || "" }, body: d.body.trim() };
  } catch { return { meta: {}, body: raw }; }
}
function openEditor({ raw, meta, body, itemId = null, readonlySample = false, heading, sourceName }) {
  if (raw != null) ({ meta, body } = splitRaw(raw));
  edState = { itemId, readonlySample, sourceName };
  for (const k of F) $("#f_" + k).value = meta?.[k] ?? "";
  if (!$("#f_type").value) $("#f_type").value = "policy";
  $("#f_body").value = body || "";
  $("#edTitle").textContent = heading || (readonlySample ? "Sample document — saving makes your own copy" : itemId ? "Edit document" : "New document");
  $("#edSave").textContent = readonlySample ? "Save as my copy" : "Save";
  $("#edAI").classList.toggle("hide", !S.sample);
  $("#edMsg").textContent = "";
  preview();
  $("#ed").showModal();
}
function buildRaw() {
  const v = k => $("#f_" + k).value.trim();
  const lines = ["---", `doc_id: ${v("doc_id")}`, `title: ${v("title")}`, `version: ${v("version")}`, `effective: ${v("effective")}`, `type: ${v("type")}`, `authority: ${v("authority") || 1}`];
  if (v("amends")) lines.push(`amends: ${v("amends")}`);
  if (v("expires")) lines.push(`expires: ${v("expires")}`);
  lines.push("---", "", $("#f_body").value.trim(), "");
  return lines.join("\n");
}
function preview() {
  const raw = buildRaw();
  try {
    const d = C.parseDocument(raw, "This document");
    if (!/^[a-z0-9][a-z0-9._-]*$/i.test(d.doc_id)) throw new Error("Document id may use letters, digits, dots, dashes and underscores only");
    const ch = new C.Engine([d]).chunks;
    const secs = [...new Map(ch.map(c => [c.key, c])).values()];
    $("#edPrev").innerHTML = `<p class="small">${secs.length} section${secs.length === 1 ? "" : "s"} found.</p><ol>${secs.map(c => `<li><b>§${esc(c.section)}</b> ${esc(c.heading)} <span class="mut">(${c.text.length} chars)</span></li>`).join("")}</ol>`
      + (secs.length < 2 ? '<p class="small" style="color:var(--amb)">Tip: split the text into sections with lines like “## 1 Heading” so versions line up section by section.</p>' : "");
    $("#edSave").disabled = false; return true;
  } catch (e) {
    $("#edPrev").innerHTML = `<p class="small" style="color:var(--red)">${esc(e.message.replace(/^This document: /, ""))}</p>`;
    $("#edSave").disabled = true; return false;
  }
}
$("#edForm").addEventListener("input", preview);
$("#edForm").addEventListener("submit", e => e.preventDefault());
$("#edCancel").addEventListener("click", () => $("#ed").close());
$("#edSave").addEventListener("click", async () => {
  if (!preview()) return;
  const raw = buildRaw(), d = C.parseDocument(raw, "doc");
  const id = edState.itemId || uid("doc");
  const name = `${d.doc_id} v${d.version}`;
  const clash = S.engine.docs.find(x => x.doc_id === d.doc_id && x.version === d.version && x.origin === "yours" && x.itemId !== id);
  if (clash) { $("#edMsg").textContent = `You already have version ${d.version} of ${d.doc_id}. Use a new version number.`; $("#edMsg").style.color = "var(--red)"; return; }
  await saveItem({ id, kind: "doc", name, raw, updated: Date.now() });
  $("#ed").close(); rebuild(); toast("Saved " + name);
});
$("#edHead").addEventListener("click", () => { $("#f_body").value = detectHeadings($("#f_body").value); preview(); });
$("#edAI").addEventListener("click", async () => {
  if (!S.sample) return;
  const body = $("#f_body").value.trim(); if (!body) { $("#edMsg").textContent = "Add some text first."; return; }
  const b = $("#edAI"); b.disabled = true; b.textContent = "Claude is reading…";
  const known = [...new Set(S.engine.docs.map(d => `${d.doc_id} (${d.title}, latest v${Math.max(...S.engine.docs.filter(x => x.doc_id === d.doc_id).map(x => x.version))})`))].join("; ");
  const prompt = `You prepare documents for a versioned document library. Read the document text and return ONLY a JSON object with these keys:
doc_id (short kebab-case id; reuse an existing id if this is a new version of one of these: ${known || "none"}),
title, version (integer; next version if it matches an existing id, else 1), effective (YYYY-MM-DD date it takes effect, from the text if stated, else ""),
type (one of policy, amendment, handbook, guideline, contract, regulation, other), authority (1-5; formal policies/regulations 3-4, amendments/circulars that override 4, handbooks/FAQs 1),
amends (comma-separated "doc_id#section" targets if this text explicitly amends or replaces sections of an existing document, else ""), expires (YYYY-MM-DD or ""),
body (the full text, unchanged in wording, but with every section heading rewritten as a Markdown line "## <number> <heading>"; number sections 1, 2, 3 if they have no numbers).
Filename: ${edState.sourceName || "unknown"}
Document text:
"""
${body.slice(0, 24000)}
"""`;
  try {
    const r = await S.sample.json(prompt, { modelTier: "default" });
    for (const k of F) if (r && r[k] != null && r[k] !== "") $("#f_" + k).value = String(r[k]);
    if (r && typeof r.body === "string" && r.body.length > body.length * 0.6) $("#f_body").value = r.body;
    $("#edMsg").textContent = "Claude filled in the details. Check them before saving."; $("#edMsg").style.color = "";
  } catch (e) {
    $("#edMsg").textContent = e && e.code === "not_granted" ? "Claude isn't available here." : "Claude couldn't fill this in. You can enter the details yourself.";
  } finally { b.disabled = false; b.textContent = "Fill details with Claude"; preview(); }
});
function detectHeadings(text) {
  let n = 0;
  return text.split("\n").map(line => {
    const l = line.trim();
    if (!l || l.startsWith("## ")) return line;
    let m = l.match(/^(?:section|clause|article)?\s*(\d+(?:\.\d+)*)[.)]?\s+([A-Z][^.!?]{1,80})$/i);
    if (m && l.length < 90) return `## ${m[1]} ${m[2].replace(/[:\s]+$/, "")}`;
    if (/^[A-Z][A-Z0-9 &,'()/-]{3,60}$/.test(l) && /[A-Z]{3}/.test(l)) {
      n++; const t = l.toLowerCase().replace(/(^|\s)\S/g, s => s.toUpperCase());
      return `## ${n} ${t}`;
    }
    if (/^#{1,3}\s+/.test(l)) return "## " + l.replace(/^#{1,3}\s+/, "");
    return line;
  }).join("\n");
}

/* ---------------------------------------------------------- uploads */
const loadScript = src => new Promise((res, rej) => { if (document.querySelector(`script[src="${src}"]`)) return res(); const s = document.createElement("script"); s.src = src; s.onload = res; s.onerror = () => rej(new Error("couldn't load " + src)); document.head.append(s); });
async function pdfText(buf) {
  const base = "https://cdnjs.cloudflare.com/ajax/libs/pdf.js/3.11.174/";
  await loadScript(base + "pdf.min.js"); await loadScript(base + "pdf.worker.min.js");
  const lib = window.pdfjsLib; lib.GlobalWorkerOptions.workerSrc = base + "pdf.worker.min.js";
  const pdf = await lib.getDocument({ data: new Uint8Array(buf) }).promise;
  const pages = [];
  for (let i = 1; i <= pdf.numPages; i++) {
    const tc = await (await pdf.getPage(i)).getTextContent();
    let s = ""; for (const it of tc.items) { s += it.str; s += it.hasEOL ? "\n" : (it.str.endsWith(" ") ? "" : " "); }
    pages.push(s.replace(/[ \t]+\n/g, "\n").replace(/ {2,}/g, " "));
  }
  return pages.join("\n\n");
}
async function docxText(buf) {
  await loadScript("https://cdnjs.cloudflare.com/ajax/libs/mammoth/1.6.0/mammoth.browser.min.js");
  return (await window.mammoth.extractRawText({ arrayBuffer: buf })).value;
}
async function handleFiles(files) {
  const queue = [];
  for (const f of files) {
    const ext = f.name.toLowerCase().split(".").pop();
    try {
      toast("Reading " + f.name + "…");
      let text;
      if (ext === "pdf") text = await pdfText(await f.arrayBuffer());
      else if (ext === "docx") text = await docxText(await f.arrayBuffer());
      else if (["md", "markdown", "txt"].includes(ext)) text = await f.text();
      else { toast(f.name + ": unsupported file type"); continue; }
      text = text.replace(/\r\n/g, "\n");
      if (/^\uFEFF?---\s*\n/.test(text)) {
        try {
          const d = C.parseDocument(text, f.name);
          await saveItem({ id: uid("doc"), kind: "doc", name: f.name, raw: text, updated: Date.now() });
          toast(`Added ${d.title} v${d.version}`); continue;
        } catch {}
      }
      queue.push({ name: f.name, text });
    } catch (e) { toast(`${f.name}: ${e.message || "couldn't read it"}`); }
  }
  rebuild();
  if (queue.length) openImport(queue);
}
function openImport(queue) {
  const { name, text } = queue.shift();
  const base = name.replace(/\.[^.]+$/, "");
  const idg = base.toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "").slice(0, 40) || "document";
  openEditor({ meta: { doc_id: idg, title: base.replace(/[_-]+/g, " "), version: 1, effective: "", type: "policy", authority: 3 },
    body: detectHeadings(text.trim()), heading: `Import ${name}${queue.length ? ` (${queue.length} more after this)` : ""}`, sourceName: name });
  $("#edMsg").textContent = S.sample ? "Set the date it took effect, or let Claude fill in the details." : "Set the date it took effect and check the sections.";
  if (queue.length) $("#ed").addEventListener("close", () => openImport(queue), { once: true });
}
$("#upload").addEventListener("change", e => { handleFiles([...e.target.files]); e.target.value = ""; });
const drop = $("#drop");
["dragenter", "dragover"].forEach(t => drop.addEventListener(t, e => { e.preventDefault(); drop.classList.add("on"); }));
["dragleave", "drop"].forEach(t => drop.addEventListener(t, e => { e.preventDefault(); drop.classList.remove("on"); }));
drop.addEventListener("drop", e => handleFiles([...e.dataTransfer.files]));

/* ---------------------------------------------------------- scorecard */
$("#t_today").value = S.today;
function goldRows() {
  const rows = [];
  if (S.includeSamples && !S.replaced.size) for (const g of S.gold) rows.push({ ...g, today: g.today || "2026-12-17", origin: "sample" });
  for (const t of userTests()) rows.push({ q: t.q, expect_in_answer: t.expect || [], forbid_in_answer: t.forbid || [], today: t.today || S.today, origin: "yours", id: t.id });
  return rows;
}
function runEval() {
  const rows = goldRows();
  if (!rows.length) { $("#kpis").innerHTML = ""; $("#evalOut").innerHTML = '<p class="empty">No tests yet. Add one above, or include the sample documents to use the built-in set.</p>'; return; }
  const res = C.runEval(S.engine, rows, S.today);
  const pct = f => res.length ? Math.round(100 * res.filter(f).length / res.length) : 0;
  const cp = res.length ? Math.round(100 * res.reduce((s, r) => s + r.answer.verification.precision, 0) / res.length) : 0;
  const k = [["Tests passing", pct(r => r.pass) + "%"], ["Right version used", pct(r => r.checks.governing) + "%"], ["Correct facts, no stale ones", pct(r => r.checks.answer) + "%"],
    ["Citations in force", pct(r => r.checks.temporal) + "%"], ["Conflicts flagged correctly", pct(r => r.checks.conflict) + "%"], ["Sentences verified", cp + "%"]];
  $("#kpis").innerHTML = `<div class="kpis">${k.map(([l, v]) => `<div class="kpi"><b>${v}</b><span>${l}</span></div>`).join("")}</div>`;
  const names = { governing: "wrong version", answer: "wrong facts", temporal: "cited an out-of-date source", conflict: "conflict flag", mode: "wrong mode" };
  $("#evalOut").innerHTML = `<div class="scroll"><table class="stack"><thead><tr><th>Question</th><th>Result</th><th>Answer</th><th></th></tr></thead><tbody>${res.map((r, i) => `
    <tr class="clk" data-i="${i}"><td>${esc(r.row.q)} <span class="mut small">${r.row.origin === "yours" ? "· your test" : ""}</span></td>
    <td>${r.pass ? '<span class="pill">pass</span>' : `<span class="pill red">fail</span> <span class="small">${esc(Object.entries(r.checks).filter(([, v]) => !v).map(([x]) => names[x]).join(", "))}</span>`}</td>
    <td class="small">${esc(r.answer.answer.slice(0, 150))}${r.answer.answer.length > 150 ? "…" : ""}</td>
    <td>${r.row.origin === "yours" ? `<button class="btn sm" data-del="${esc(r.row.id)}">Remove</button>` : ""}</td></tr>`).join("")}</tbody></table></div>`;
  $("#evalNote").textContent = `${res.length} tests run against ${S.engine.docs.length} documents.` + (S.replaced.size ? " The built-in tests are hidden because you replaced some sample documents." : "");
  $("#evalOut").onclick = async e => {
    const del = e.target.closest("button[data-del]");
    if (del) { await deleteItem(del.dataset.del); runEval(); return; }
    const tr = e.target.closest("tr.clk"); if (!tr) return;
    const r = res[+tr.dataset.i];
    $("#today").value = S.today = r.row.today; setPin(null);
    $("#q").value = r.row.q; location.hash = "ask"; ask(r.row.q);
  };
}
$("#runEval").addEventListener("click", runEval);
$("#addTest").addEventListener("submit", async e => {
  e.preventDefault();
  const q = $("#t_q").value.trim(); if (q.length < 3) { toast("Write a question first"); return; }
  const list = s => s.split(",").map(x => x.trim()).filter(Boolean);
  await saveItem({ id: uid("test"), kind: "test", q, expect: list($("#t_in").value), forbid: list($("#t_out").value), today: $("#t_today").value || S.today, updated: Date.now() });
  $("#t_q").value = $("#t_in").value = $("#t_out").value = "";
  runEval(); toast("Test added");
});

/* ---------------------------------------------------------- how */
$("#steps").innerHTML = [
  ["Read the date", "Phrases like “in March 2024”, “Q3 2024”, “last year”, “before July 2025” or “currently” become an exact as-of date. A named period also becomes a window, so the app can warn if the answer changed during it. Two dates plus “changed” switches to a comparison."],
  ["Search only what was in force", "Keyword scoring (BM25) and meaning-based scoring run together and are merged. Anything whose dates don't cover the as-of date is removed, so an old or future version can't sneak into the answer."],
  ["Apply amendments", "If an amendment was valid on that date and targets a retrieved section, the section is marked overridden and the amendment goes first. Amendments only override versions issued before them."],
  ["Catch disagreements", "Figures such as $210, 45 days or 16 weeks are pulled out and lined up across documents. Two documents conflict only when their claims are each other's closest match, and the higher-authority (then newer) document wins."],
  ["Write the answer", "Claude is given the labelled sources with their dates and status, and told to answer for that date and cite every sentence. Instant mode picks the best sentences straight from the governing documents instead."],
  ["Check every sentence", "Each number in the answer must appear in the source it cites, and most of its words must be covered. Anything unbacked is flagged."],
].map(([t, p], i) => `<div class="step"><i>${i + 1}</i><div><h3>${t}</h3><p>${p}</p></div></div>`).join("");

/* ---------------------------------------------------------- routing */
const VIEWS = ["ask", "history", "timeline", "library", "scorecard", "how"];
function route() {
  const v = VIEWS.includes(location.hash.slice(1)) ? location.hash.slice(1) : "ask";
  for (const x of VIEWS) $("#v-" + x).classList.toggle("hide", x !== v);
  for (const a of $$(".dock a")) { if (a.getAttribute("href") === "#" + v) a.setAttribute("aria-current", "page"); else a.removeAttribute("aria-current"); }
  paintDock();
  if (v === "timeline") renderTimeline();
  if (v === "history") renderHistory();
  if (v === "scorecard" && !$("#evalOut").innerHTML) runEval();
  if (v === "ask") placeCursors();
}
addEventListener("hashchange", route);

/* ---------------------------------------------------------- bottom menu */
const NAMES = { ask: "Ask", history: "History", timeline: "Timeline", library: "Library", scorecard: "Scorecard", how: "How it works" };
let dockMin = LS.get("chronorag.dockCollapsed", false);
function paintDock() {
  const v = VIEWS.includes(location.hash.slice(1)) ? location.hash.slice(1) : "ask";
  $("#dock").classList.toggle("collapsed", dockMin);
  document.body.classList.toggle("docked-min", dockMin);
  $("#dockLabel").textContent = NAMES[v];
  const t = $("#dockToggle");
  t.setAttribute("aria-expanded", String(!dockMin));
  t.setAttribute("aria-label", dockMin ? `Show menu (on ${NAMES[v]})` : "Hide menu");
}
$("#dockToggle").addEventListener("click", () => { dockMin = !dockMin; LS.set("chronorag.dockCollapsed", dockMin); paintDock(); });

function disableClaude() {
  const b = $('#modeSeg button[data-m="claude"]');
  b.disabled = true; b.title = "Claude isn't available in this view";
  if (S.mode === "claude") S.mode = "instant";
  paintMode(); $("#edAI").classList.add("hide");
}

/* ---------------------------------------------------------- boot */
async function boot() {
  renderChips(); route();
  try {
    const r = await fetch("data/corpus.json"); const j = await r.json();
    S.samples = j.docs; S.gold = j.gold;
  } catch { toast("Couldn't load the sample documents"); }
  S.items = LS.get("chronorag.items", []);
  applySettings(); rebuild(); paintHistCount();
  await store.init();
  if (store.kind === "account") {
    try { S.items = await store.load(); }
    catch { store.kind = "browser"; store.db = null; toast("Couldn't reach your saved documents; using this browser for now"); }
    applySettings(); rebuild(); paintHistCount();
    if (!$("#v-history").classList.contains("hide")) renderHistory();
  }
  S.sample = await use("sample");
  if (!S.sample) disableClaude();
  else { paintMode(); $("#edAI").classList.remove("hide"); }
}
function applySettings() {
  const s = S.items.find(x => x.id === "settings");
  if (s) { S.includeSamples = s.includeSamples !== false; if (s.mode) S.mode = s.mode; }
  paintMode();
}
boot();
}
