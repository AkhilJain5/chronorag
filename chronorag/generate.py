"""Answer generation.

Two interchangeable generators share one context format:

* `ClaudeGenerator` — calls the Anthropic API (set ANTHROPIC_API_KEY; model via
  CHRONORAG_MODEL). The prompt carries each source's validity interval and
  status so the model can reason about time and precedence explicitly.
* `ExtractiveGenerator` — offline, deterministic: picks the best-supported
  sentences from the governing sources. Used automatically when no key is set,
  and in tests/evaluation for reproducibility.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field

from .documents import Chunk
from .text import content_tokens, numbers_in, split_sentences, tokenize


@dataclass
class ContextBlock:
    label: str            # e.g. "C1"
    chunk: Chunk
    status: str           # "in force" | "overridden" | "conflicting (lower precedence)"
    note: str = ""


@dataclass
class GenerationInput:
    question: str
    retrieval_query: str
    as_of_desc: str
    blocks: list[ContextBlock]
    conflict_notes: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    as_of: str = ""


SYSTEM_PROMPT = """You answer questions about an organisation's policies using ONLY the numbered sources provided.
Rules:
- Answer for the stated as-of date. Each source shows the period it was in force.
- Sources marked OVERRIDDEN were displaced by an amendment on that date: use the amendment instead, and say so briefly.
- Sources marked CONFLICTING disagree with a higher-precedence source: give the governing value and mention the discrepancy in one short sentence.
- Cite every factual sentence with source labels like [C1] or [C1][C3]. Never cite a source for something it does not say.
- If the sources do not answer the question, say so plainly. Do not use outside knowledge.
- Be concise: 1-4 sentences, then nothing else."""


def render_context(gi: GenerationInput) -> str:
    parts = [f"As-of: {gi.as_of_desc}", ""]
    for b in gi.blocks:
        c = b.chunk
        status = b.status.upper() + (f" — {b.note}" if b.note else "")
        parts.append(
            f"[{b.label}] {c.doc_title} v{c.version}, §{c.section} {c.heading}\n"
            f"    in force: {c.validity_label()} | authority {c.authority} | status: {status}\n"
            f"    {c.text.strip()}"
        )
    if gi.conflict_notes:
        parts += ["", "Detected discrepancies:"] + [f"- {n}" for n in gi.conflict_notes]
    if gi.warnings:
        parts += ["", "Temporal warnings:"] + [f"- {w}" for w in gi.warnings]
    return "\n".join(parts)


class ClaudeGenerator:
    name = "claude"

    def __init__(self, model: str | None = None, max_tokens: int = 500):
        import anthropic  # optional dependency

        self.client = anthropic.Anthropic()
        self.model = model or os.environ.get("CHRONORAG_MODEL", "claude-sonnet-5-5")
        self.max_tokens = max_tokens

    def generate(self, gi: GenerationInput) -> str:
        msg = self.client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            system=SYSTEM_PROMPT,
            messages=[{
                "role": "user",
                "content": f"{render_context(gi)}\n\nQuestion: {gi.question}",
            }],
        )
        return "".join(getattr(p, "text", "") for p in msg.content).strip()


class ExtractiveGenerator:
    """Deterministic sentence-selection answerer with citations."""

    name = "extractive"

    def __init__(self, max_sentences: int = 2):
        self.max_sentences = max_sentences

    def _score(self, sent: str, q_tokens: set[str], rank: int, is_amend: bool) -> float:
        toks = content_tokens(sent)
        if not toks:
            return 0.0
        overlap = len(toks & q_tokens) / (len(q_tokens) ** 0.5 or 1)
        has_number = 0.35 if numbers_in(sent) else 0.0
        amend_bonus = 0.6 if is_amend else 0.0
        return overlap + has_number + amend_bonus - 0.12 * rank

    def generate(self, gi: GenerationInput) -> str:
        q_tokens = content_tokens(gi.retrieval_query)
        governing = [b for b in gi.blocks if b.status == "in force"]
        if not governing:
            return f"I could not find a policy in force {gi.as_of_desc} that answers this."
        cands: list[tuple[float, str, str, int]] = []
        for rank, b in enumerate(governing[:4]):
            for s in split_sentences(b.chunk.text):
                cands.append((self._score(s, q_tokens, rank, b.chunk.is_amendment), s, b.label,
                              len(content_tokens(s) & q_tokens)))
        cands.sort(key=lambda x: -x[0])
        chosen, used = [], set()
        best = cands[0][0] if cands else 0.0
        for score, s, label, overlap in cands:
            if score <= 0.3 or s in used or score < 0.6 * best:
                continue
            # supporting sentences must come from the lead source or clearly match the question
            if chosen and label != chosen[0].rsplit("[", 1)[1].rstrip("]") and overlap < 2:
                continue
            chosen.append(f"{s} [{label}]")
            used.add(s)
            if len(chosen) >= self.max_sentences:
                break
        if not chosen:
            return f"I could not find a policy in force {gi.as_of_desc} that answers this."

        answer = f"As of {gi.as_of or gi.as_of_desc}: " + " ".join(chosen)
        cited = " ".join(chosen)
        overridden = [b for b in gi.blocks if b.status == "overridden"
                      and any(f"[{lab}]" in cited for lab in re.findall(r"\[(C\d+)\]", b.note))]
        if overridden:
            o = overridden[0]
            answer += (f" Note: {o.chunk.doc_title} §{o.chunk.section} [{o.label}] was "
                       f"temporarily overridden on this date ({o.note}).")
        if gi.conflict_notes:
            answer += " Discrepancy: " + gi.conflict_notes[0]
        for w in gi.warnings[:1]:
            answer += f" Caution: {w}"
        return answer


def make_generator(kind: str = "auto"):
    if kind == "extractive":
        return ExtractiveGenerator()
    if kind in ("auto", "claude") and os.environ.get("ANTHROPIC_API_KEY"):
        try:
            return ClaudeGenerator()
        except ImportError:
            if kind == "claude":
                raise
    if kind == "claude":
        raise RuntimeError("ANTHROPIC_API_KEY is not set")
    return ExtractiveGenerator()


CITE_RE = re.compile(r"\[(C\d+)\]")
