/* ChronoRAG engine — time-aware, contradiction-aware RAG (browser + node). */
const ChronoRAG = (() => {
  "use strict";

  /* ---------------------------------------------------------------- text */
  const STOP = new Set(`a an the and or but if of to in on at by for with from as is are was were be been
    being it its this that these those there their they them i me my we our you your
    do does did can could would should will shall may might must have has had not no
    so than then too very what which who whom when where why how all any each into
    about over under also just only up out such per via`.split(/\s+/));
  const TOKEN_RE = /\$?\d+(?:[.,]\d+)*%?|[a-z]+(?:'[a-z]+)?/g;
  const SUFFIXES = ["ations", "ation", "ments", "ment", "ings", "ing", "ies", "ed", "es", "s"];

  function stem(w) {
    if (w.length <= 4 || /^[\d$]/.test(w)) return w;
    for (const suf of SUFFIXES) {
      if (w.endsWith(suf) && w.length - suf.length >= 3) {
        if (suf === "ies") return w.slice(0, -3) + "y";
        if (suf === "es" && !/(ses|xes|ches|shes)$/.test(w)) return w.slice(0, -1);
        return w.slice(0, -suf.length);
      }
    }
    return w;
  }
  function tokenize(text, keep = false) {
    let t = text.toLowerCase().match(TOKEN_RE) || [];
    if (!keep) t = t.filter(x => !STOP.has(x));
    return t.map(stem);
  }
  const contentTokens = text => new Set(tokenize(text).filter(t => t.length > 2 || /^[\d$]/.test(t)));
  function splitSentences(text) {
    text = text.replace(/\n- /g, " . ").replace(/\n\* /g, " . ").replace(/\s+/g, " ").trim();
    return text.split(/(?<=[.!?])\s+(?=[A-Z\[\("'$0-9])/)
      .map(s => s.trim().replace(/^[ .]+|[ .]+$/g, ""))
      .filter(s => s.length > 3)
      .map(s => /[.!?]$/.test(s) ? s : s + ".");
  }
  const numbersIn = text => new Set((text.match(/\$?\d+(?:[.,]\d+)*%?/g) || [])
    .map(n => n.replace(/,/g, "").replace(/^\$/, "").replace(/%$/, "")));
  const inter = (a, b) => { const o = new Set(); for (const x of a) if (b.has(x)) o.add(x); return o; };
  const union = (a, b) => new Set([...a, ...b]);

  /* --------------------------------------------------------------- dates */
  // Dates are ISO strings "YYYY-MM-DD": string comparison == chronological.
  const pad = n => String(n).padStart(2, "0");
  const ymd = (y, m, d) => `${y}-${pad(m)}-${pad(d)}`;
  function addDays(iso, n) {
    const [y, m, d] = iso.split("-").map(Number);
    const t = new Date(Date.UTC(y, m - 1, d + n));
    return ymd(t.getUTCFullYear(), t.getUTCMonth() + 1, t.getUTCDate());
  }
  const monthEnd = (y, m) => ymd(y, m, new Date(Date.UTC(y, m, 0)).getUTCDate());
  const isISO = s => /^\d{4}-\d{2}-\d{2}$/.test(s) && !isNaN(Date.parse(s));
  const minD = (a, b) => (a < b ? a : b);

  /* ----------------------------------------------------------- documents */
  const MAX_CHUNK = 900;

  function parseDocument(raw, source = "document") {
    const m = raw.replace(/^\uFEFF/, "").replace(/\r\n/g, "\n").match(/^---\s*\n([\s\S]*?)\n---\s*\n?/);
    if (!m) throw new Error(`${source}: missing front matter (--- header ---)`);
    const meta = {};
    for (let line of m[1].split("\n")) {
      line = line.split(" #")[0].trimEnd();
      if (!line.trim() || !line.includes(":")) continue;
      const i = line.indexOf(":");
      meta[line.slice(0, i).trim()] = line.slice(i + 1).trim();
    }
    for (const k of ["doc_id", "title", "version", "effective"])
      if (!meta[k]) throw new Error(`${source}: header is missing '${k}'`);
    if (!isISO(meta.effective)) throw new Error(`${source}: 'effective' must be YYYY-MM-DD`);
    if (meta.expires && !isISO(meta.expires)) throw new Error(`${source}: 'expires' must be YYYY-MM-DD`);
    const version = parseInt(meta.version, 10);
    if (isNaN(version)) throw new Error(`${source}: 'version' must be a number`);
    return {
      doc_id: meta.doc_id, title: meta.title, version,
      effective: meta.effective, doc_type: meta.type || "policy",
      authority: parseInt(meta.authority || "1", 10) || 1,
      amends: (meta.amends || "").split(",").map(s => s.trim()).filter(Boolean),
      expires: meta.expires || null, source,
      body: raw.replace(/\r\n/g, "\n").slice(m[0].length),
    };
  }

  const slug = s => (s.toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-+|-+$/g, "").slice(0, 40) || "section");

  function splitLong(text) {
    if (text.length <= MAX_CHUNK) return [text];
    const parts = []; let cur = "";
    for (const para of text.split(/\n\s*\n/)) {
      if (cur && cur.length + para.length > MAX_CHUNK) { parts.push(cur.trim()); cur = ""; }
      cur += para + "\n\n";
    }
    if (cur.trim()) parts.push(cur.trim());
    return parts;
  }

  function chunkDocument(doc) {
    const sections = [];
    const re = /^##\s+(.+?)\s*$/gm;
    const matches = [...doc.body.matchAll(re)];
    const preamble = matches.length ? doc.body.slice(0, matches[0].index) : doc.body;
    const pl = preamble.trim().split("\n").filter(l => !l.startsWith("# ")).join("\n").trim();
    if (pl) sections.push(["0", "Preamble", pl]);
    matches.forEach((m, i) => {
      const end = i + 1 < matches.length ? matches[i + 1].index : doc.body.length;
      const text = doc.body.slice(m.index + m[0].length, end).trim();
      const num = m[1].match(/^(\d+(?:\.\d+)*)\.?\s+(.*)$/);
      const [section, heading] = num ? [num[1], num[2]] : [slug(m[1]), m[1]];
      if (text) sections.push([section, heading, text]);
    });
    const out = [];
    for (const [section, heading, text] of sections) {
      const pieces = splitLong(text);
      pieces.forEach((piece, j) => out.push({
        chunk_id: `${doc.doc_id}@v${doc.version}#${section}${pieces.length > 1 ? ":p" + (j + 1) : ""}`,
        doc_id: doc.doc_id, version: doc.version, section, heading, text: piece,
        doc_title: doc.title, doc_type: doc.doc_type, authority: doc.authority,
        valid_from: doc.effective, valid_to: null, amends: [...doc.amends],
        key: `${doc.doc_id}#${section}`, source: doc.source,
      }));
    }
    return out;
  }
  const isValidOn = (c, d) => c.valid_from <= d && (c.valid_to === null || d <= c.valid_to);
  const validity = c => `${c.valid_from} → ${c.valid_to || "present"}`;
  const isAmend = c => c.amends.length > 0;

  /* ------------------------------------------------------------ timeline */
  function buildChunks(docs) {
    const byId = new Map();
    for (const d of docs) { if (!byId.has(d.doc_id)) byId.set(d.doc_id, []); byId.get(d.doc_id).push(d); }
    const chunks = [];
    for (const [id, vs] of byId) {
      vs.sort((a, b) => a.effective.localeCompare(b.effective) || a.version - b.version);
      const seen = new Set();
      vs.forEach((doc, i) => {
        if (seen.has(doc.version)) throw new Error(`duplicate version ${doc.version} for '${id}'`);
        seen.add(doc.version);
        let to = i + 1 < vs.length ? addDays(vs[i + 1].effective, -1) : null;
        if (doc.expires && (to === null || doc.expires < to)) to = doc.expires;
        for (const c of chunkDocument(doc)) { c.valid_to = to; chunks.push(c); }
      });
    }
    return chunks;
  }

  class Timeline {
    constructor(chunks) {
      this.chunks = chunks; this.byKey = new Map();
      for (const c of chunks) { if (!this.byKey.has(c.key)) this.byKey.set(c.key, []); this.byKey.get(c.key).push(c); }
      for (const l of this.byKey.values()) l.sort((a, b) => a.valid_from.localeCompare(b.valid_from));
    }
    validOn(d) { return this.chunks.filter(c => isValidOn(c, d)); }
    sectionAt(key, d) { return (this.byKey.get(key) || []).filter(c => isValidOn(c, d)); }
    history(key) { return [...(this.byKey.get(key) || [])]; }
    overridesOn(d) {
      const out = [];
      for (const a of this.chunks) {
        if (!isAmend(a) || !isValidOn(a, d)) continue;
        for (const t of a.amends) for (const base of this.sectionAt(t, d))
          if (base.valid_from <= a.valid_from) out.push({ amendment: a, target: base });
      }
      return out;
    }
    amendmentsFor(key) { return this.chunks.filter(c => c.amends.includes(key)); }
    changesBetween(key, s, e) { return (this.byKey.get(key) || []).filter(c => s < c.valid_from && c.valid_from <= e); }
  }

  /* --------------------------------------------------------------- index */
  const SYNONYMS = {
    "per diem": ["meal allowance", "daily meal"], "pto": ["annual leave", "vacation"],
    "vacation": ["annual leave"], "holiday": ["annual leave"], "maternity": ["parental leave"],
    "paternity": ["parental leave"], "hotel": ["lodging", "accommodation"], "lodging": ["hotel"],
    "expense report": ["expense claim", "reimbursement"], "reimbursed": ["reimbursement", "expense claim"],
    "fly": ["air travel", "flight"], "train": ["rail"], "sick day": ["sick leave"],
  };
  function expandQuery(q) {
    const low = q.toLowerCase(), extra = [];
    for (const [k, syns] of Object.entries(SYNONYMS)) if (low.includes(k)) extra.push(...syns);
    return extra.length ? q + " " + extra.join(" ") : q;
  }
  const docText = c => `${c.heading}. ${c.heading}. ${c.doc_title}. ${c.text}`;

  class BM25 {
    constructor(docs, k1 = 1.4, b = 0.75) {
      this.k1 = k1; this.b = b;
      this.tfs = docs.map(d => { const m = new Map(); for (const t of d) m.set(t, (m.get(t) || 0) + 1); return m; });
      this.lens = docs.map(d => d.length);
      this.avg = this.lens.reduce((a, x) => a + x, 0) / (docs.length || 1);
      const df = new Map();
      for (const d of docs) for (const t of new Set(d)) df.set(t, (df.get(t) || 0) + 1);
      this.idf = new Map(); const n = docs.length;
      for (const [t, f] of df) this.idf.set(t, Math.log(1 + (n - f + 0.5) / (f + 0.5)));
    }
    scores(q) {
      return this.tfs.map((tf, i) => {
        const norm = this.k1 * (1 - this.b + this.b * this.lens[i] / (this.avg || 1));
        let s = 0;
        for (const t of q) { const f = tf.get(t); if (f) s += this.idf.get(t) * f * (this.k1 + 1) / (f + norm); }
        return s;
      });
    }
  }

  function fnv(str, seed) {
    let h = seed >>> 0;
    for (let i = 0; i < str.length; i++) { h ^= str.charCodeAt(i); h = Math.imul(h, 16777619) >>> 0; }
    return h >>> 0;
  }
  class HashingEmbedder {
    constructor(dim = 4096) { this.dim = dim; this.idf = null; }
    features(text) {
      const w = tokenize(text), f = w.map(x => "w:" + x);
      for (let i = 0; i + 1 < w.length; i++) f.push(`b:${w[i]}_${w[i + 1]}`);
      for (const x of w) { const p = `#${x}#`; for (let i = 0; i + 3 <= p.length; i++) f.push("c:" + p.slice(i, i + 3)); }
      return f;
    }
    hash(f) { return [fnv(f, 2166136261) % this.dim, (fnv(f, 374761393) & 1) ? 1 : -1]; }
    raw(text) {
      const v = new Float64Array(this.dim), cnt = new Map();
      for (const f of this.features(text)) cnt.set(f, (cnt.get(f) || 0) + 1);
      for (const [f, c] of cnt) { const [i, s] = this.hash(f); v[i] += s * (1 + Math.log(c)); }
      return v;
    }
    fit(texts) {
      const df = new Float64Array(this.dim);
      for (const t of texts) for (const i of new Set(this.features(t).map(f => this.hash(f)[0]))) df[i]++;
      this.idf = df.map(x => Math.log((1 + texts.length) / (1 + x)) + 1);
      return this;
    }
    encode(text) {
      const v = this.raw(text); let n = 0;
      for (let i = 0; i < v.length; i++) { v[i] *= this.idf[i]; n += v[i] * v[i]; }
      n = Math.sqrt(n) || 1;
      for (let i = 0; i < v.length; i++) v[i] /= n;
      return v;
    }
  }

  class HybridIndex {
    constructor(chunks, rrfK = 60) {
      this.chunks = chunks; this.rrfK = rrfK;
      const texts = chunks.map(docText);
      this.bm25 = new BM25(texts.map(t => tokenize(t)));
      this.emb = new HashingEmbedder().fit(texts.length ? texts : [""]);
      this.vecs = texts.map(t => this.emb.encode(t));
    }
    search(query, k = 8, where = null, depth = 50) {
      const q = expandQuery(query);
      const mask = this.chunks.map(c => (where ? where(c) : true));
      if (!mask.some(Boolean)) return [];
      const lex = this.bm25.scores(tokenize(q));
      const qv = this.emb.encode(q);
      const dense = this.vecs.map(v => { let s = 0; for (let i = 0; i < v.length; i++) if (v[i]) s += v[i] * qv[i]; return s; });
      const rank = (sc, needPos) => {
        const idx = sc.map((_, i) => i).filter(i => mask[i]).sort((a, b) => sc[b] - sc[a]).slice(0, depth);
        const r = new Map(); idx.forEach((i, pos) => { if (!needPos || sc[i] > 0) r.set(i, pos); }); return r;
      };
      const lr = rank(lex, true), dr = rank(dense, false);
      const fused = new Map();
      for (const i of new Set([...lr.keys(), ...dr.keys()])) {
        let s = 0;
        if (lr.has(i)) s += 1 / (this.rrfK + lr.get(i) + 1);
        if (dr.has(i)) s += 1 / (this.rrfK + dr.get(i) + 1);
        fused.set(i, s);
      }
      return [...fused.keys()].sort((a, b) => fused.get(b) - fused.get(a)).slice(0, k)
        .map(i => ({ chunk: this.chunks[i], score: fused.get(i), bm25Rank: lr.get(i) ?? null, denseRank: dr.get(i) ?? null }));
    }
  }

  /* ------------------------------------------------------------ temporal */
  const MONTHS = { jan: 1, feb: 2, mar: 3, apr: 4, may: 5, jun: 6, jul: 7, aug: 8, sep: 9, oct: 10, nov: 11, dec: 12 };
  const MON = "(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)";
  const DIFF_WORDS = /\b(chang\w*|differ\w*|compar\w*|evolv\w*|updat\w*|versus|vs\.?)\b/i;
  const CONNECTORS = /\b(as of|as at|in effect on|effective|back in|during|between|from|since|until|before|after|in|on|at|for|and|to)\s*$/i;

  function findPeriods(text, today) {
    const low = text.toLowerCase(), taken = [], found = [];
    const free = (a, b) => taken.every(([s, e]) => b <= s || a >= e);
    const add = (m, start, end) => {
      const a = m.index, b = a + m[0].length;
      if (free(a, b) && isISO(start) && isISO(end)) { taken.push([a, b]); found.push({ start, end, text: m[0], span: [a, b] }); }
    };
    const each = (re, fn) => { for (const m of low.matchAll(re)) fn(m); };
    each(/\b(\d{4})-(\d{2})-(\d{2})\b/g, m => { const d = ymd(+m[1], +m[2], +m[3]); add(m, d, d); });
    each(new RegExp(`\\b${MON}\\.?\\s+(\\d{1,2})(?:st|nd|rd|th)?,?\\s+(\\d{4})\\b`, "g"),
      m => { const d = ymd(+m[3], MONTHS[m[1].slice(0, 3)], +m[2]); add(m, d, d); });
    each(new RegExp(`\\b(\\d{1,2})(?:st|nd|rd|th)?\\s+${MON}\\.?,?\\s+(\\d{4})\\b`, "g"),
      m => { const d = ymd(+m[3], MONTHS[m[2].slice(0, 3)], +m[1]); add(m, d, d); });
    each(new RegExp(`\\b${MON}\\.?,?\\s+(\\d{4})\\b`, "g"),
      m => { const y = +m[2], mo = MONTHS[m[1].slice(0, 3)]; add(m, ymd(y, mo, 1), monthEnd(y, mo)); });
    each(/\b(?:q([1-4])\s*(\d{4})|(\d{4})\s*q([1-4]))\b/g, m => {
      const [q, y] = m[1] ? [+m[1], +m[2]] : [+m[4], +m[3]];
      add(m, ymd(y, 3 * q - 2, 1), monthEnd(y, 3 * q));
    });
    each(/\b(early|mid|late)[- ](\d{4})\b/g, m => {
      const y = +m[2], r = { early: [1, 4], mid: [5, 8], late: [9, 12] }[m[1]];
      add(m, ymd(y, r[0], 1), monthEnd(y, r[1]));
    });
    each(/\b(?:fy\s?)?(19\d{2}|20\d{2})\b/g, m => add(m, ymd(+m[1], 1, 1), ymd(+m[1], 12, 31)));
    const ty = +today.slice(0, 4);
    each(/\blast year\b/g, m => add(m, ymd(ty - 1, 1, 1), ymd(ty - 1, 12, 31)));
    each(/\bthis year\b/g, m => add(m, ymd(ty, 1, 1), today));
    each(/\b(currently|current|right now|now|today|at present|presently)\b/g, m => add(m, today, today));
    return found.sort((a, b) => a.span[0] - b.span[0]);
  }

  function stripPeriods(text, periods) {
    let out = text;
    for (const p of [...periods].sort((a, b) => b.span[0] - a.span[0])) {
      const head = out.slice(0, p.span[0]).replace(CONNECTORS, "");
      out = head + " " + out.slice(p.span[1]);
    }
    return out.replace(/\s+/g, " ").replace(/^[ ,?]+|[ ,?]+$/g, "") + "?";
  }

  function parseTemporal(question, today) {
    const periods = findPeriods(question, today);
    const clean = periods.length ? stripPeriods(question, periods) : question;
    const base = { question, clean, window: null, compare: null, explicit: true };
    if (periods.length >= 2 && DIFF_WORDS.test(question)) {
      let d1 = minD(periods[0].end, today), d2 = minD(periods[1].end, today);
      if (d1 > d2) [d1, d2] = [d2, d1];
      return { ...base, mode: "diff", as_of: d2, compare: [d1, d2], description: `comparing ${d1} with ${d2}` };
    }
    if (periods.length === 1 && DIFF_WORDS.test(question) && /\bsince\b/i.test(question)) {
      const d1 = minD(periods[0].end, today);
      return { ...base, mode: "diff", as_of: today, compare: [d1, today], description: `comparing ${d1} with today (${today})` };
    }
    if (periods.length) {
      const p = periods[0];
      if (/\bbefore\s*$/i.test(question.slice(0, p.span[0]))) {
        const d = addDays(p.start, -1);
        return { ...base, mode: "point", as_of: d, description: `as of ${d} (just before ${p.text})` };
      }
      const end = minD(p.end, today);
      if (p.start === p.end) return { ...base, mode: "point", as_of: end, description: `as of ${end}` };
      return { ...base, mode: "point", as_of: end, window: [p.start, end],
        description: `as of ${end} (end of '${p.text}', window ${p.start} → ${end})` };
    }
    return { ...base, clean: question, mode: "point", as_of: today, explicit: false, description: `as of today (${today})` };
  }

  /* ----------------------------------------------------------- conflicts */
  const UNITS = { "day": "days", "days": "days", "business days": "days", "calendar days": "days", "week": "weeks",
    "weeks": "weeks", "month": "months", "months": "months", "hour": "hours", "hours": "hours", "km": "km",
    "kilometres": "km", "kilometers": "km" };
  const FACT_RE = /(\$\s?\d+(?:,\d{3})*(?:\.\d+)?)|(\d+(?:\.\d+)?)\s?%|(\d+(?:\.\d+)?)\s+(business days|calendar days|days?|weeks?|months?|hours?|km|kilometres|kilometers)\b/gi;
  const UNIT_WORDS = new Set(["day", "days", "week", "weeks", "month", "months", "hour", "hours", "km", "business", "calendar"]);

  function renderFact(f) {
    const v = Number.isInteger(f.value) ? f.value : +f.value.toFixed(2);
    return f.unit === "usd" ? `$${v}` : f.unit === "pct" ? `${v}%` : `${v} ${f.unit}`;
  }
  function extractFacts(text) {
    const facts = [];
    for (const sent of splitSentences(text)) {
      const ctx = new Set([...contentTokens(sent)].filter(t => !/^[\d$]/.test(t) && !UNIT_WORDS.has(t)));
      for (const m of sent.matchAll(FACT_RE)) {
        let value, unit;
        if (m[1]) { value = parseFloat(m[1].replace(/[$,\s]/g, "")); unit = "usd"; }
        else if (m[2]) { value = parseFloat(m[2]); unit = "pct"; }
        else { value = parseFloat(m[3]); unit = UNITS[m[4].toLowerCase()]; }
        facts.push({ value, unit, sentence: sent, context: ctx });
      }
    }
    return facts;
  }
  const jaccard = (a, b) => (a.size && b.size ? inter(a, b).size / union(a, b).size : 0);

  function precedence(a, b) {
    if (a.authority !== b.authority) {
      const [w, l] = a.authority > b.authority ? [a, b] : [b, a];
      return [w, l, `it has higher authority (${w.authority} vs ${l.authority})`];
    }
    const [w, l] = a.valid_from >= b.valid_from ? [a, b] : [b, a];
    return [w, l, `it is more recent (effective ${w.valid_from} vs ${l.valid_from})`];
  }

  function detectConflicts(chunks, pool = null, query = null, threshold = 0.25) {
    pool = pool || chunks;
    const facts = new Map(chunks.map(c => [c.chunk_id, extractFacts(c.text)]));
    const factsOf = c => { if (!facts.has(c.chunk_id)) facts.set(c.chunk_id, extractFacts(c.text)); return facts.get(c.chunk_id); };
    const df = new Map();
    for (const c of pool) for (const t of contentTokens(c.text)) df.set(t, (df.get(t) || 0) + 1);
    const idf = new Map([...df].map(([t, n]) => [t, Math.log(1 + pool.length / n)]));
    let qt = query ? new Set([...contentTokens(query)].filter(t => idf.has(t) && !UNIT_WORDS.has(t) && !/^[\d$]/.test(t))) : null;
    const relevant = f => {
      if (!qt || !qt.size) return true;
      let mass = 0, hit = 0;
      for (const t of qt) { mass += idf.get(t); if (f.context.has(t)) hit += idf.get(t); }
      return hit >= 0.5 * mass;
    };
    const contain = (f, g) => {
      let tot = 0, hit = 0;
      for (const t of f.context) { const w = idf.get(t) ?? 1; tot += w; if (g.context.has(t)) hit += w; }
      return tot ? hit / tot : 0;
    };
    const bestMatch = (f, cs) => {
      let best = 0, bf = null;
      for (const c of cs) for (const g of factsOf(c)) if (g.unit === f.unit) {
        const s = contain(f, g);
        if (s > best || (s === best && bf && g.value === f.value)) { best = s; bf = g; }
      }
      return bf;
    };
    const out = [], seen = new Set();
    for (let i = 0; i < chunks.length; i++) for (let j = i + 1; j < chunks.length; j++) {
      const a = chunks[i], b = chunks[j];
      if (a.doc_id === b.doc_id || b.amends.includes(a.key) || a.amends.includes(b.key)) continue;
      let dis = null, agree = 0;
      for (const fa of facts.get(a.chunk_id)) for (const fb of facts.get(b.chunk_id)) {
        if (fa.unit !== fb.unit) continue;
        const s = jaccard(fa.context, fb.context);
        if (s < threshold) continue;
        if (fa.value === fb.value) agree = Math.max(agree, s);
        else if (!dis || s > dis[0]) dis = [s, fa, fb];
      }
      if (!dis || dis[0] < agree) continue;
      const [sim, fa, fb] = dis;
      if (!(relevant(fa) && relevant(fb))) continue;
      const ga = bestMatch(fa, pool.filter(c => c.doc_id === b.doc_id));
      const gb = bestMatch(fb, pool.filter(c => c.doc_id === a.doc_id));
      if (!ga || !gb || ga.sentence !== fb.sentence || gb.sentence !== fa.sentence) continue;
      const [w, l, reason] = precedence(a, b);
      const [wf, lf] = w === a ? [fa, fb] : [fb, fa];
      const key = `${w.key}|${l.key}|${wf.unit}`;
      if (!seen.has(key)) { seen.add(key); out.push({ winner: w, loser: l, winnerFact: wf, loserFact: lf, similarity: sim, reason }); }
    }
    return out;
  }
  const describeConflict = c => `'${c.loser.doc_title}' (v${c.loser.version}) says ${renderFact(c.loserFact)}, but '${c.winner.doc_title}' (v${c.winner.version}) says ${renderFact(c.winnerFact)}, which governs because ${c.reason}.`;

  /* ------------------------------------------------------------ generate */
  const SYSTEM_PROMPT = `You answer questions about an organisation's documents using ONLY the numbered sources provided.
Rules:
- Answer for the stated as-of date. Each source shows the period it was in force.
- Sources marked OVERRIDDEN were displaced by an amendment on that date: use the amendment instead, and say so briefly.
- Sources marked CONFLICTING disagree with a higher-precedence source: give the governing value and mention the discrepancy in one short sentence.
- Cite every factual sentence with source labels like [C1] or [C1][C3], placed at the end of the sentence. Never cite a source for something it does not say.
- Begin with "As of YYYY-MM-DD:" using the as-of date.
- If the sources do not answer the question, say so plainly. Do not use outside knowledge.
- Be concise: 1-4 sentences, plain text, no markdown, nothing else.`;

  function renderContext(gi) {
    const parts = [`As-of: ${gi.asOfDesc}`, ""];
    for (const b of gi.blocks) {
      const c = b.chunk;
      parts.push(`[${b.label}] ${c.doc_title} v${c.version}, §${c.section} ${c.heading}\n    in force: ${validity(c)} | authority ${c.authority} | status: ${b.status.toUpperCase()}${b.note ? " — " + b.note : ""}\n    ${c.text.trim()}`);
    }
    if (gi.conflictNotes.length) parts.push("", "Detected discrepancies:", ...gi.conflictNotes.map(n => "- " + n));
    if (gi.warnings.length) parts.push("", "Temporal warnings:", ...gi.warnings.map(w => "- " + w));
    return parts.join("\n");
  }

  function extractive(gi) {
    const qt = contentTokens(gi.retrievalQuery);
    const gov = gi.blocks.filter(b => b.status === "in force");
    const none = `I could not find a document in force ${gi.asOfDesc} that answers this.`;
    if (!gov.length) return none;
    const cands = [];
    gov.slice(0, 4).forEach((b, rank) => {
      for (const s of splitSentences(b.chunk.text)) {
        const toks = contentTokens(s); if (!toks.size) continue;
        const overlap = inter(toks, qt).size;
        const score = overlap / (Math.sqrt(qt.size) || 1) + (numbersIn(s).size ? 0.35 : 0) + (isAmend(b.chunk) ? 0.6 : 0) - 0.12 * rank;
        cands.push({ score, s, label: b.label, overlap });
      }
    });
    cands.sort((a, b) => b.score - a.score);
    const chosen = [], used = new Set(), best = cands.length ? cands[0].score : 0;
    let lead = null;
    for (const c of cands) {
      if (c.score <= 0.3 || used.has(c.s) || c.score < 0.6 * best) continue;
      if (lead && c.label !== lead && c.overlap < 2) continue;
      chosen.push(`${c.s} [${c.label}]`); used.add(c.s); lead = lead || c.label;
      if (chosen.length >= 2) break;
    }
    if (!chosen.length) return none;
    let ans = `As of ${gi.asOf}: ` + chosen.join(" ");
    const cited = chosen.join(" ");
    const ov = gi.blocks.filter(b => b.status === "overridden" && [...b.note.matchAll(/\[(C\d+)\]/g)].some(m => cited.includes(`[${m[1]}]`)));
    if (ov.length) ans += ` Note: ${ov[0].chunk.doc_title} §${ov[0].chunk.section} [${ov[0].label}] was temporarily overridden on this date (${ov[0].note}).`;
    if (gi.conflictNotes.length) ans += " Discrepancy: " + gi.conflictNotes[0];
    if (gi.warnings.length) ans += " Caution: " + gi.warnings[0];
    return ans;
  }

  /* -------------------------------------------------------------- verify */
  const CITE_RE = /\[(C\d+)\]/g;
  function verify(answer, blocks, minCov = 0.5) {
    const byLabel = new Map(blocks.map(b => [b.label, b]));
    const checks = [];
    const trimmed = answer.trim();
    const body = trimmed.replace(/^(As of [^:]{4,60}):\s*/, "");
    if (body !== trimmed) checks.push({ sentence: trimmed.split(":")[0], citations: [], status: "framing", coverage: 1, missing: [] });
    const sents = body.split(/(?<=[.!?])\s+(?=[A-Z])|(?<=\])\s+(?=[A-Z])/).map(s => s.trim()).filter(Boolean);
    for (const sent of sents) {
      const labels = [...sent.matchAll(CITE_RE)].map(m => m[1]);
      const plain = sent.replace(CITE_RE, "");
      const core = plain.replace(/^(Note|Discrepancy|Caution):\s*/, "");
      if (!labels.length) {
        const note = /^(Caution|Note):/.test(plain);
        const framing = note || /^(as of|i could not|the sources do not|no document|no policy)/i.test(core);
        checks.push({ sentence: sent, citations: [], status: framing ? "framing" : "uncited", coverage: 0, missing: [] });
        continue;
      }
      if (labels.some(l => !byLabel.has(l))) { checks.push({ sentence: sent, citations: labels, status: "bad-citation", coverage: 0, missing: [] }); continue; }
      const src = labels.map(l => { const b = byLabel.get(l), c = b.chunk; return `${c.text} ${c.doc_title} ${c.heading} ${c.valid_from} ${c.valid_to || ""} ${b.note}`; }).join(" ");
      const st = contentTokens(src), sn = numbersIn(src);
      const claim = numbersIn(core.replace(/\b\d{4}-\d{2}-\d{2}\b/g, "")); claim.delete("0");
      for (const l of labels) { claim.delete(byLabel.get(l).chunk.section); claim.delete(String(byLabel.get(l).chunk.version)); }
      const missing = [...claim].filter(n => !sn.has(n)).sort();
      const toks = new Set([...contentTokens(core)].filter(t => !/^[\d$]/.test(t)));
      const cov = toks.size ? inter(toks, st).size / toks.size : 1;
      checks.push({ sentence: sent, citations: labels, status: !missing.length && cov >= minCov ? "supported" : "unsupported", coverage: +cov.toFixed(2), missing });
    }
    const cited = checks.filter(c => c.citations.length);
    return {
      checks,
      ok: checks.every(c => c.status === "supported" || c.status === "framing"),
      precision: cited.length ? cited.filter(c => c.status === "supported").length / cited.length : 0,
    };
  }

  /* ------------------------------------------------------------ line diff */
  function lineDiff(a, b) {
    const n = a.length, m = b.length, L = Array.from({ length: n + 1 }, () => new Array(m + 1).fill(0));
    for (let i = n - 1; i >= 0; i--) for (let j = m - 1; j >= 0; j--) L[i][j] = a[i] === b[j] ? L[i + 1][j + 1] + 1 : Math.max(L[i + 1][j], L[i][j + 1]);
    const ops = []; let i = 0, j = 0;
    while (i < n && j < m) {
      if (a[i] === b[j]) { ops.push(["=", a[i]]); i++; j++; }
      else if (L[i + 1][j] >= L[i][j + 1]) ops.push(["-", a[i++]]);
      else ops.push(["+", b[j++]]);
    }
    while (i < n) ops.push(["-", a[i++]]);
    while (j < m) ops.push(["+", b[j++]]);
    return ops;
  }

  function subject(sentence, value) {
    const head = sentence.includes(value) ? sentence.split(value)[0] : sentence;
    const w = head.replace(/[()]/g, " ").split(/\s+/).filter(Boolean).slice(-5);
    return w.length ? w.join(" ").replace(/[,:]+$/, "") + " " : "";
  }

  /* ------------------------------------------------------------ pipeline */
  class Engine {
    constructor(docs) {
      this.docs = docs;
      this.chunks = buildChunks(docs);
      this.timeline = new Timeline(this.chunks);
      this.index = new HybridIndex(this.chunks);
    }
    static fromRaw(files) {
      const docs = [], errors = [];
      for (const f of files) { try { docs.push(parseDocument(f.raw, f.name)); } catch (e) { errors.push(e.message); } }
      const eng = new Engine(docs); eng.errors = errors; return eng;
    }

    prepare(question, opts = {}) {
      const today = opts.today || todayISO();
      const tq = parseTemporal(question, today);
      if (opts.asOf) Object.assign(tq, { as_of: opts.asOf, window: null, mode: "point", explicit: true, description: `as of ${opts.asOf}` });
      return tq.mode === "diff" ? this.diff(tq, opts.k || 6) : this.point(tq, opts.k || 6);
    }

    point(tq, k) {
      const hits = this.index.search(tq.clean, k, c => isValidOn(c, tq.as_of));
      const chunks = hits.map(h => h.chunk);
      const overrides = this.timeline.overridesOn(tq.as_of), overridden = new Map();
      for (const o of overrides) if (chunks.includes(o.target)) {
        overridden.set(o.target.chunk_id, o.amendment);
        if (!chunks.includes(o.amendment)) chunks.splice(chunks.indexOf(o.target), 0, o.amendment);
      }
      for (const o of overrides) if (chunks.includes(o.amendment) && chunks.includes(o.target)) {
        if (chunks.indexOf(o.amendment) > chunks.indexOf(o.target)) {
          chunks.splice(chunks.indexOf(o.amendment), 1);
          chunks.splice(chunks.indexOf(o.target), 0, o.amendment);
        }
        overridden.set(o.target.chunk_id, o.amendment);
      }
      const live = chunks.filter(c => !overridden.has(c.chunk_id));
      const pool = this.timeline.validOn(tq.as_of).filter(c => !overridden.has(c.chunk_id));
      const conflicts = detectConflicts(live.slice(0, Math.max(4, k)), pool, tq.clean);
      const losers = new Map(conflicts.map(c => [c.loser.chunk_id, c]));
      const labels = new Map(chunks.map((c, i) => [c.chunk_id, `C${i + 1}`]));
      const order = { "in force": 0, "overridden": 1, "conflicting": 2 };
      const blocks = chunks.map(c => {
        if (overridden.has(c.chunk_id)) {
          const a = overridden.get(c.chunk_id);
          return { label: labels.get(c.chunk_id), chunk: c, status: "overridden", note: `superseded by ${a.doc_title} [${labels.get(a.chunk_id)}], in force ${validity(a)}` };
        }
        if (losers.has(c.chunk_id)) {
          const cf = losers.get(c.chunk_id);
          return { label: labels.get(c.chunk_id), chunk: c, status: "conflicting", note: `disagrees with ${labels.get(cf.winner.chunk_id)}; ${cf.reason}` };
        }
        return { label: labels.get(c.chunk_id), chunk: c, status: "in force", note: "" };
      }).sort((a, b) => order[a.status] - order[b.status]);
      const conflictNotes = conflicts.map(cf => `${cf.loser.doc_title} [${labels.get(cf.loser.chunk_id)}] says ${renderFact(cf.loserFact)}, but ${cf.winner.doc_title} [${labels.get(cf.winner.chunk_id)}] says ${renderFact(cf.winnerFact)}, which governs because ${cf.reason}.`);
      const warnings = this.windowWarnings(tq, blocks);
      const gi = { question: tq.question, retrievalQuery: tq.clean, asOfDesc: tq.description, asOf: tq.as_of, blocks, conflictNotes, warnings };
      return { tq, blocks, conflicts, warnings, hits, gi, diffs: [], overridden };
    }

    windowWarnings(tq, blocks) {
      if (!tq.window) return [];
      const [s, e] = tq.window, out = [], seen = new Set();
      for (const b of blocks.filter(b => b.status === "in force").slice(0, 2)) {
        const key = b.chunk.key; if (seen.has(key)) continue; seen.add(key);
        const ch = this.timeline.changesBetween(key, s, e), prior = this.timeline.sectionAt(key, s);
        if (ch.length && prior.length) out.push(`${b.chunk.doc_title} §${b.chunk.section} changed during this period: v${ch[ch.length - 1].version} took effect ${ch[ch.length - 1].valid_from} (v${prior[0].version} applied before that); the answer reflects ${e}.`);
        for (const a of this.timeline.amendmentsFor(key))
          if (a.valid_from <= e && (a.valid_to === null || a.valid_to >= s) && !isValidOn(a, e) && !seen.has(a.key)) {
            seen.add(a.key); out.push(`${a.doc_title} also applied for part of this period (${validity(a)}).`);
          }
      }
      return out;
    }

    sectionDiff(key, d1, d2) {
      const a = this.timeline.sectionAt(key, d1), b = this.timeline.sectionAt(key, d2);
      if (!a.length && !b.length) return null;
      const before = a[0] || null, after = b[0] || null, ref = after || before;
      const title = `${ref.doc_title} §${ref.section} (${ref.heading})`;
      const changes = [], added = [], removed = [], ops = [];
      if (before && after && before.chunk_id !== after.chunk_id) {
        const fa = extractFacts(before.text), fb = extractFacts(after.text), used = new Set();
        for (const x of fa) {
          let best = -1, bs = 0;
          fb.forEach((y, j) => {
            if (y.unit !== x.unit || used.has(j)) return;
            const s = inter(x.context, y.context).size / (union(x.context, y.context).size || 1);
            if (s > bs) { bs = s; best = j; }
          });
          if (best >= 0 && bs >= 0.2) {
            used.add(best); const y = fb[best];
            if (y.value !== x.value) changes.push(`${subject(x.sentence, renderFact(x))}${renderFact(x)} → ${renderFact(y)}`.trim());
          }
        }
        const sa = before.text.split("\n").map(s => s.trim()).filter(Boolean);
        const sb = after.text.split("\n").map(s => s.trim()).filter(Boolean);
        for (const op of lineDiff(sa, sb)) { ops.push(op); if (op[0] === "+") added.push(op[1]); if (op[0] === "-") removed.push(op[1]); }
      }
      return { key, title, before, after, changes, added, removed, ops };
    }

    diff(tq, k) {
      const [d1, d2] = tq.compare;
      const hits = this.index.search(tq.clean, k * 2, c => isValidOn(c, d1) || isValidOn(c, d2));
      const keys = [], top = hits.length ? hits[0].score : 0;
      for (const h of hits) {
        if (h.score < 0.85 * top) break;
        if (!keys.includes(h.chunk.key) && !isAmend(h.chunk)) keys.push(h.chunk.key);
      }
      let diffs = keys.slice(0, 3).map(key => this.sectionDiff(key, d1, d2)).filter(Boolean);
      const changed = diffs.filter(d => d.changes.length || d.added.length || d.removed.length || (!d.before) !== (!d.after));
      diffs = changed.length ? changed : diffs.slice(0, 1);
      const blocks = [], lines = [];
      for (const d of diffs) {
        for (const [c, tag] of [[d.before, "before"], [d.after, "after"]])
          if (c && !blocks.some(b => b.chunk === c)) blocks.push({ label: `C${blocks.length + 1}`, chunk: c, status: "in force", note: tag });
        const lab = new Map(blocks.map(b => [b.chunk.chunk_id, b.label]));
        if (d.before && d.after && d.before.chunk_id === d.after.chunk_id) { lines.push(`${d.title} did not change between ${d1} and ${d2} [${lab.get(d.after.chunk_id)}].`); continue; }
        if (!d.before) { lines.push(`${d.title} was introduced in v${d.after.version} on ${d.after.valid_from} [${lab.get(d.after.chunk_id)}].`); continue; }
        if (!d.after) { lines.push(`${d.title} was removed after ${d.before.valid_to} [${lab.get(d.before.chunk_id)}].`); continue; }
        const cite = `[${lab.get(d.before.chunk_id)}][${lab.get(d.after.chunk_id)}]`;
        const head = `${d.title} changed from v${d.before.version} (${d.before.valid_from}) to v${d.after.version} (${d.after.valid_from})`;
        if (d.changes.length) {
          lines.push(`${head}: ${d.changes.join("; ")} ${cite}.`);
          for (const nw of d.added) if (/\d/.test(nw) && !d.changes.some(v => nw.includes(v.split(" → ").pop())))
            lines.push(`New in v${d.after.version}: ${nw.replace(/\.$/, "")} [${lab.get(d.after.chunk_id)}].`);
        } else lines.push(`${head}; the wording changed but no figures did ${cite}.`);
      }
      const warnings = [];
      for (const d of diffs) for (const a of this.timeline.amendmentsFor(d.key))
        if (a.valid_from <= d2 && (a.valid_to === null || a.valid_to >= d1)) { warnings.push(`${a.doc_title} temporarily amended ${d.title} (${validity(a)}).`); break; }
      let text = lines.join(" ") || `No matching sections were found for ${tq.description}.`;
      if (warnings.length) text += " Caution: " + warnings[0];
      return { tq, blocks, conflicts: [], warnings, hits, diffs, diffText: text, gi: null };
    }

    answerExtractive(prep) {
      const text = prep.tq.mode === "diff" ? prep.diffText : (prep.blocks.length ? extractive(prep.gi) : `No document in the corpus was in force ${prep.tq.description}.`);
      return { ...prep, answer: text, verification: verify(text, prep.blocks), generator: prep.tq.mode === "diff" ? "version comparison" : "instant" };
    }
    ask(q, opts = {}) { return this.answerExtractive(this.prepare(q, opts)); }
  }

  function todayISO() { const d = new Date(); return ymd(d.getFullYear(), d.getMonth() + 1, d.getDate()); }

  function runEval(engine, gold, today) {
    const res = [];
    for (const r of gold) {
      const a = engine.ask(r.q, { today: r.today || today });
      const labels = new Map(a.blocks.map(b => [b.label, b]));
      const gov = new Set(a.blocks.filter(b => b.status === "in force").map(b => b.chunk.chunk_id));
      const low = a.answer.toLowerCase();
      const g = !r.expect_chunk || gov.has(r.expect_chunk);
      const ans = (r.expect_in_answer || []).every(e => low.includes(e.toLowerCase())) && !(r.forbid_in_answer || []).some(f => low.includes(f.toLowerCase()));
      const dates = a.tq.mode === "point" ? [a.tq.as_of] : a.tq.compare;
      const cited = [...new Set([...a.answer.matchAll(CITE_RE)].map(m => m[1]))].filter(l => labels.has(l));
      const t = cited.every(l => dates.some(d => isValidOn(labels.get(l).chunk, d)));
      const c = !("expect_conflict" in r) || (a.conflicts.length > 0) === r.expect_conflict;
      const m = !r.expect_mode || a.tq.mode === r.expect_mode;
      res.push({ row: r, answer: a, checks: { governing: g, answer: ans, temporal: t, conflict: c, mode: m }, pass: g && ans && t && c && m });
    }
    return res;
  }

  return { Engine, parseDocument, parseTemporal, detectConflicts, describeConflict, extractFacts, renderFact,
    verify, renderContext, SYSTEM_PROMPT, runEval, validity, isValidOn, isAmend, todayISO, addDays, isISO, lineDiff };
})();
if (typeof module !== "undefined") module.exports = ChronoRAG;
if (typeof window !== "undefined") window.ChronoRAG = ChronoRAG;
