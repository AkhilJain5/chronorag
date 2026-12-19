"""Cross-document contradiction detection.

Two retrieved chunks *conflict* when they come from different documents, are
both in force on the as-of date, and state different quantities about what
looks like the same thing (same unit + overlapping wording around the number).

Resolution follows an explicit precedence: higher `authority` wins; ties go to
the more recently effective document. The loser is not dropped — it is shown
to the generator and the user, labelled, so nothing is silently hidden.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass

from .documents import Chunk
from .text import content_tokens, split_sentences

_UNITS = {
    "day": "days", "days": "days", "business days": "days", "calendar days": "days",
    "week": "weeks", "weeks": "weeks", "month": "months", "months": "months",
    "hour": "hours", "hours": "hours", "km": "km", "kilometres": "km", "kilometers": "km",
}
_FACT_RE = re.compile(
    r"(?P<money>\$\s?\d+(?:,\d{3})*(?:\.\d+)?)"
    r"|(?P<pct>\d+(?:\.\d+)?)\s?%"
    r"|(?P<num>\d+(?:\.\d+)?)\s+(?P<unit>business days|calendar days|days?|weeks?|months?|hours?|km|kilometres|kilometers)\b",
    re.I,
)
_UNIT_WORDS = {"day", "days", "week", "weeks", "month", "months", "hour", "hours", "km", "business", "calendar"}


@dataclass(frozen=True)
class Fact:
    value: float
    unit: str
    sentence: str
    context: frozenset

    def render(self) -> str:
        v = int(self.value) if self.value == int(self.value) else self.value
        if self.unit == "usd":
            return f"${v}"
        if self.unit == "pct":
            return f"{v}%"
        return f"{v} {self.unit}"


def extract_facts(text: str) -> list[Fact]:
    facts = []
    for sent in split_sentences(text):
        ctx = frozenset(t for t in content_tokens(sent)
                        if not t[0].isdigit() and t[0] != "$" and t not in _UNIT_WORDS)
        for m in _FACT_RE.finditer(sent):
            if m["money"]:
                val, unit = float(m["money"].replace("$", "").replace(",", "").strip()), "usd"
            elif m["pct"]:
                val, unit = float(m["pct"]), "pct"
            else:
                val, unit = float(m["num"]), _UNITS[m["unit"].lower()]
            facts.append(Fact(val, unit, sent, ctx))
    return facts


def _jaccard(a: frozenset, b: frozenset) -> float:
    return len(a & b) / len(a | b) if a and b else 0.0


@dataclass
class Conflict:
    winner: Chunk
    loser: Chunk
    winner_fact: Fact
    loser_fact: Fact
    similarity: float
    reason: str

    def describe(self) -> str:
        return (f"'{self.loser.doc_title}' (v{self.loser.version}) says {self.loser_fact.render()}, "
                f"but '{self.winner.doc_title}' (v{self.winner.version}) says "
                f"{self.winner_fact.render()}, which governs because {self.reason}.")


def _precedence(a: Chunk, b: Chunk) -> tuple[Chunk, Chunk, str]:
    if a.authority != b.authority:
        w, l = (a, b) if a.authority > b.authority else (b, a)
        return w, l, f"it has higher authority ({w.authority} vs {l.authority})"
    w, l = (a, b) if a.valid_from >= b.valid_from else (b, a)
    return w, l, f"it is more recent (effective {w.valid_from} vs {l.valid_from})"


def _containment(f: Fact, g: Fact, idf: dict[str, float]) -> float:
    """IDF-weighted share of f's context that g's context also contains."""
    total = sum(idf.get(t, 1.0) for t in f.context)
    return sum(idf.get(t, 1.0) for t in f.context & g.context) / total if total else 0.0


def _best_match(f: Fact, chunks: list[Chunk], facts: dict[str, list[Fact]],
                idf: dict[str, float]) -> tuple[float, Fact | None]:
    """The claim in `chunks` that best covers what `f` talks about."""
    best, best_f = 0.0, None
    for c in chunks:
        if c.chunk_id not in facts:
            facts[c.chunk_id] = extract_facts(c.text)
        for g in facts[c.chunk_id]:
            if g.unit == f.unit:
                sim = _containment(f, g, idf)
                if sim > best or (sim == best and best_f is not None and g.value == f.value):
                    best, best_f = sim, g
    return best, best_f


def detect_conflicts(
    chunks: list[Chunk],
    pool: list[Chunk] | None = None,
    query: str | None = None,
    threshold: float = 0.25,
) -> list[Conflict]:
    """Find contradictions among `chunks` (usually the top retrieved, in force).

    pool  -- all chunks in force on the as-of date. A disagreement between A and
             B only counts if the two claims are each other's best-aligned
             counterpart across the two documents (IDF-weighted). This rejects
             e.g. "20 days annual leave" vs "5 days carryover" when the policy
             also states 20 days of annual leave elsewhere.
    query -- if given, both clashing claims must cover at least half of the
             question's (IDF-weighted) vocabulary, so an unrelated discrepancy
             elsewhere in the same documents doesn't hijack the answer.
    """
    pool = pool or chunks
    q_tokens = content_tokens(query) if query else None
    facts: dict[str, list[Fact]] = {c.chunk_id: extract_facts(c.text) for c in chunks}
    df: dict[str, int] = {}
    for c in pool:
        for t in content_tokens(c.text):
            df[t] = df.get(t, 0) + 1
    idf = {t: math.log(1 + len(pool) / n) for t, n in df.items()}
    if q_tokens is not None:
        q_tokens = {t for t in q_tokens if t in idf and t not in _UNIT_WORDS
                    and not t[0].isdigit() and t[0] != "$"}

    def relevant(f: Fact) -> bool:
        if not q_tokens:
            return True
        mass = sum(idf[t] for t in q_tokens)
        return sum(idf[t] for t in q_tokens & f.context) >= 0.5 * mass
    out: list[Conflict] = []
    seen = set()
    for i, a in enumerate(chunks):
        for b in chunks[i + 1:]:
            if a.doc_id == b.doc_id:
                continue
            # amendments are handled by the override model, not as conflicts
            if a.key in b.amends or b.key in a.amends:
                continue
            best_dis, best_agree = None, 0.0
            for fa in facts[a.chunk_id]:
                for fb in facts[b.chunk_id]:
                    if fa.unit != fb.unit:
                        continue
                    sim = _jaccard(fa.context, fb.context)
                    if sim < threshold:
                        continue
                    if fa.value == fb.value:
                        best_agree = max(best_agree, sim)
                    elif best_dis is None or sim > best_dis[0]:
                        best_dis = (sim, fa, fb)
            if not best_dis or best_dis[0] < best_agree:
                continue
            sim, fa, fb = best_dis
            if not (relevant(fa) and relevant(fb)):
                continue
            # explained away by a better-aligned agreeing claim in the other document?
            _, ga = _best_match(fa, [c for c in pool if c.doc_id == b.doc_id], facts, idf)
            _, gb = _best_match(fb, [c for c in pool if c.doc_id == a.doc_id], facts, idf)
            # require *mutual* best alignment: each claim is the other's closest
            # counterpart in the other document; otherwise they talk about
            # different things (or the other doc agrees elsewhere).
            if ga is None or gb is None or ga.sentence != fb.sentence or gb.sentence != fa.sentence:
                continue
            w, l, why = _precedence(a, b)
            wf, lf = (fa, fb) if w is a else (fb, fa)
            pair = (w.key, l.key, wf.unit)
            if pair not in seen:
                seen.add(pair)
                out.append(Conflict(w, l, wf, lf, sim, why))
    return out
