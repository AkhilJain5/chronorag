"""End-to-end ChronoRAG pipeline.

    question
      │  temporal.parse ──► as-of date / window / comparison
      ▼
    hybrid retrieval (BM25 + dense, RRF) restricted to chunks in force on as-of
      │  + pull in any amendment that overrides a retrieved section
      ▼
    override resolution ──► conflict detection & precedence
      ▼
    context assembly (labels, validity, status) ──► generator (Claude / extractive)
      ▼
    citation verification ──► Answer (text, sources, conflicts, warnings, checks)

Comparison questions ("what changed between X and Y") take a separate path that
aligns sections across versions and produces a structured diff.
"""
from __future__ import annotations

import difflib
import os
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

from .conflicts import Conflict, detect_conflicts, extract_facts
from .documents import Chunk, load_corpus
from .generate import ContextBlock, GenerationInput, make_generator, render_context
from .index import Hit, HybridIndex
from .temporal import TemporalQuery, parse
from .timeline import Timeline, build_chunks
from .verify import Verification, verify


def today_default() -> date:
    env = os.environ.get("CHRONORAG_TODAY")
    return date.fromisoformat(env) if env else date.today()


@dataclass
class SectionDiff:
    key: str
    title: str
    before: Chunk | None
    after: Chunk | None
    value_changes: list[str]
    added: list[str]
    removed: list[str]


@dataclass
class Answer:
    question: str
    answer: str
    temporal: TemporalQuery
    blocks: list[ContextBlock]
    conflicts: list[Conflict] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    verification: Verification | None = None
    diffs: list[SectionDiff] = field(default_factory=list)
    generator: str = ""

    def to_dict(self) -> dict:
        return {
            "question": self.question,
            "answer": self.answer,
            "mode": self.temporal.mode,
            "as_of": self.temporal.as_of.isoformat(),
            "temporal": self.temporal.description,
            "generator": self.generator,
            "sources": [
                {
                    "label": b.label, "chunk_id": b.chunk.chunk_id, "title": b.chunk.doc_title,
                    "section": f"{b.chunk.section} {b.chunk.heading}", "version": b.chunk.version,
                    "in_force": b.chunk.validity_label(), "status": b.status, "note": b.note,
                }
                for b in self.blocks
            ],
            "conflicts": [c.describe() for c in self.conflicts],
            "warnings": self.warnings,
            "verification": None if not self.verification else {
                "ok": self.verification.ok,
                "citation_precision": round(self.verification.citation_precision, 3),
                "sentences": [vars(c) for c in self.verification.checks],
            },
            "diffs": [
                {"section": d.title, "key": d.key,
                 "before": d.before.chunk_id if d.before else None,
                 "after": d.after.chunk_id if d.after else None,
                 "value_changes": d.value_changes, "added": d.added, "removed": d.removed}
                for d in self.diffs
            ],
        }


class ChronoRAG:
    def __init__(self, chunks: list[Chunk], embedder: str = "auto", generator: str = "auto"):
        self.chunks = chunks
        self.timeline = Timeline(chunks)
        self.index = HybridIndex(chunks, embedder=embedder)
        self.generator = make_generator(generator)

    @classmethod
    def from_dir(cls, path: str | Path, **kw) -> "ChronoRAG":
        return cls(build_chunks(load_corpus(path)), **kw)

    # ------------------------------------------------------------------ point
    def retrieve(self, query: str, as_of: date, k: int = 6) -> list[Hit]:
        return self.index.search(query, k=k, where=lambda c: c.is_valid_on(as_of))

    def ask(self, question: str, k: int = 6, today: date | None = None,
            as_of: date | None = None) -> Answer:
        today = today or today_default()
        tq = parse(question, today)
        if as_of:  # explicit override from API/CLI
            tq.as_of, tq.window, tq.mode, tq.explicit = as_of, None, "point", True
            tq.description = f"as of {as_of.isoformat()}"
        if tq.mode == "diff":
            return self._diff(tq, k)
        return self._point(tq, k)

    def _point(self, tq: TemporalQuery, k: int) -> Answer:
        hits = self.retrieve(tq.clean, tq.as_of, k)
        chunks = [h.chunk for h in hits]

        # Overrides: pull in amendments that displace any retrieved section.
        overrides = self.timeline.overrides_on(tq.as_of)
        overridden: dict[str, Chunk] = {}
        for ov in overrides:
            if ov.target in chunks:
                overridden[ov.target.chunk_id] = ov.amendment
                if ov.amendment not in chunks:
                    chunks.insert(chunks.index(ov.target), ov.amendment)
        # An amendment found directly is promoted above the section it amends.
        for ov in overrides:
            if ov.amendment in chunks and ov.target in chunks:
                if chunks.index(ov.amendment) > chunks.index(ov.target):
                    chunks.remove(ov.amendment)
                    chunks.insert(chunks.index(ov.target), ov.amendment)
                overridden[ov.target.chunk_id] = ov.amendment

        live = [c for c in chunks if c.chunk_id not in overridden]
        pool = [c for c in self.timeline.valid_on(tq.as_of) if c.chunk_id not in overridden]
        conflicts = detect_conflicts(live[: max(4, k)], pool=pool, query=tq.clean)
        losers = {c.loser.chunk_id: c for c in conflicts}

        blocks: list[ContextBlock] = []
        labels: dict[str, str] = {}
        for c in chunks:
            labels[c.chunk_id] = f"C{len(labels) + 1}"
        for c in chunks:
            if c.chunk_id in overridden:
                a = overridden[c.chunk_id]
                note = f"superseded by {a.doc_title} [{labels[a.chunk_id]}], in force {a.validity_label()}"
                blocks.append(ContextBlock(labels[c.chunk_id], c, "overridden", note))
            elif c.chunk_id in losers:
                cf = losers[c.chunk_id]
                note = f"disagrees with {labels[cf.winner.chunk_id]}; {cf.reason}"
                blocks.append(ContextBlock(labels[c.chunk_id], c, "conflicting (lower precedence)", note))
            else:
                blocks.append(ContextBlock(labels[c.chunk_id], c, "in force"))
        # Governing sources first, context after.
        order = {"in force": 0, "overridden": 1, "conflicting (lower precedence)": 2}
        blocks.sort(key=lambda b: order[b.status])

        conflict_notes = [
            f"{cf.loser.doc_title} [{labels[cf.loser.chunk_id]}] says {cf.loser_fact.render()}, but "
            f"{cf.winner.doc_title} [{labels[cf.winner.chunk_id]}] says {cf.winner_fact.render()}, "
            f"which governs because {cf.reason}."
            for cf in conflicts
        ]
        warnings = self._window_warnings(tq, blocks)

        gi = GenerationInput(tq.question, tq.clean, tq.description, blocks, conflict_notes, warnings,
                             as_of=tq.as_of.isoformat())
        gen_name = self.generator.name
        if not blocks:
            text = f"No document in the corpus was in force {tq.description}."
        else:
            try:
                text = self.generator.generate(gi)
            except Exception as e:  # network/API failure -> deterministic fallback
                from .generate import ExtractiveGenerator
                text, gen_name = ExtractiveGenerator().generate(gi), "extractive (fallback)"
                warnings.append(f"LLM generation failed ({type(e).__name__}); used extractive fallback.")
        return Answer(tq.question, text, tq, blocks, conflicts, warnings,
                      verify(text, blocks), generator=gen_name)

    def _window_warnings(self, tq: TemporalQuery, blocks: list[ContextBlock]) -> list[str]:
        """If the question names a period, flag sections that changed during it."""
        if not tq.window:
            return []
        start, end = tq.window
        out, seen = [], set()
        for b in [b for b in blocks if b.status == "in force"][:2]:
            key = b.chunk.key
            if key in seen:
                continue
            seen.add(key)
            changes = self.timeline.changes_between(key, start, end)
            prior = self.timeline.section_at(key, start)
            if changes and prior:
                was = f" (v{prior[0].version} applied before that)"
                out.append(
                    f"{b.chunk.doc_title} §{b.chunk.section} changed during this period: "
                    f"v{changes[-1].version} took effect {changes[-1].valid_from}{was}; "
                    f"the answer reflects {end}."
                )
            for a in self.timeline.amendments_for(key):
                if a.valid_from <= end and (a.valid_to is None or a.valid_to >= start) \
                        and not a.is_valid_on(end) and a.key not in seen:
                    seen.add(a.key)
                    out.append(f"{a.doc_title} also applied for part of this period ({a.validity_label()}).")
        return out

    # ------------------------------------------------------------------- diff
    def _diff(self, tq: TemporalQuery, k: int) -> Answer:
        d1, d2 = tq.compare
        hits = self.index.search(tq.clean, k=k * 2,
                                 where=lambda c: c.is_valid_on(d1) or c.is_valid_on(d2))
        keys: list[str] = []
        top = hits[0].score if hits else 0.0
        for h in hits:
            if h.score < 0.85 * top:
                break
            if h.chunk.key not in keys and not h.chunk.is_amendment:
                keys.append(h.chunk.key)
        diffs = [d for d in (self._section_diff(key, d1, d2) for key in keys[:3]) if d]
        # Keep only diffs with real changes, or the top section if nothing changed.
        changed = [d for d in diffs if d.value_changes or d.added or d.removed
                   or (d.before is None) != (d.after is None)]
        diffs = changed or diffs[:1]

        blocks, lines = [], []
        for d in diffs:
            for c, tag in ((d.before, "before"), (d.after, "after")):
                if c and all(b.chunk is not c for b in blocks):
                    blocks.append(ContextBlock(f"C{len(blocks) + 1}", c, "in force", tag))
            lab = {b.chunk.chunk_id: b.label for b in blocks}
            if d.before and d.after and d.before.chunk_id == d.after.chunk_id:
                lines.append(f"{d.title} did not change between {d1} and {d2} [{lab[d.after.chunk_id]}].")
                continue
            if d.before is None:
                lines.append(f"{d.title} was introduced in v{d.after.version} on {d.after.valid_from} "
                             f"[{lab[d.after.chunk_id]}].")
                continue
            if d.after is None:
                lines.append(f"{d.title} was removed after {d.before.valid_to} [{lab[d.before.chunk_id]}].")
                continue
            cite = f"[{lab[d.before.chunk_id]}][{lab[d.after.chunk_id]}]"
            head = (f"{d.title} changed from v{d.before.version} ({d.before.valid_from}) to "
                    f"v{d.after.version} ({d.after.valid_from})")
            if d.value_changes:
                lines.append(f"{head}: " + "; ".join(d.value_changes) + f" {cite}.")
                for new in d.added:
                    if any(ch.isdigit() for ch in new) and not any(v.split(" → ")[-1] in new for v in d.value_changes):
                        lines.append(f"New in v{d.after.version}: {new.rstrip('.')} [{lab[d.after.chunk_id]}].")
            else:
                lines.append(f"{head}; the wording changed but no figures did {cite}.")
        warnings = []
        for d in diffs:
            for a in self.timeline.amendments_for(d.key):
                if a.valid_from <= d2 and (a.valid_to is None or a.valid_to >= d1):
                    warnings.append(f"{a.doc_title} temporarily amended {d.title} "
                                    f"({a.validity_label()}).")
                    break
        text = " ".join(lines) or f"No matching sections were found for {tq.description}."
        if warnings:
            text += " Caution: " + warnings[0]
        return Answer(tq.question, text, tq, blocks, [], warnings, verify(text, blocks),
                      diffs, generator="diff")

    def _section_diff(self, key: str, d1: date, d2: date) -> SectionDiff | None:
        a = self.timeline.section_at(key, d1)
        b = self.timeline.section_at(key, d2)
        if not a and not b:
            return None
        before, after = (a[0] if a else None), (b[0] if b else None)
        ref = after or before
        title = f"{ref.doc_title} §{ref.section} ({ref.heading})"
        changes, added, removed = [], [], []
        if before and after and before.chunk_id != after.chunk_id:
            fa, fb = extract_facts(before.text), extract_facts(after.text)
            used = set()
            for x in fa:
                best, best_sim = None, 0.0
                for j, y in enumerate(fb):
                    if y.unit != x.unit or j in used:
                        continue
                    sim = len(x.context & y.context) / (len(x.context | y.context) or 1)
                    if sim > best_sim:
                        best, best_sim = j, sim
                if best is not None and best_sim >= 0.2:
                    used.add(best)
                    y = fb[best]
                    if y.value != x.value:
                        subject = _subject(x.sentence, x.render())
                        changes.append(f"{subject}{x.render()} → {y.render()}".strip())
            sa = [s.strip() for s in before.text.splitlines() if s.strip()]
            sb = [s.strip() for s in after.text.splitlines() if s.strip()]
            for op in difflib.ndiff(sa, sb):
                if op.startswith("+ "):
                    added.append(op[2:])
                elif op.startswith("- "):
                    removed.append(op[2:])
        return SectionDiff(key, title, before, after, changes, added, removed)


def _subject(sentence: str, value: str) -> str:
    """Short label for a changed figure: the few words just before it."""
    head = sentence.split(value)[0] if value in sentence else sentence
    words = [w for w in head.replace("(", " ").replace(")", " ").split() if w][-5:]
    return (" ".join(words).rstrip(",:") + " ") if words else ""


__all__ = ["ChronoRAG", "Answer", "render_context"]
