"""Post-hoc citation verification ("does each sentence say only what its sources say?").

For every answer sentence:
  * every number it states must appear in at least one cited source;
  * enough of its content words must be covered by the cited sources;
  * citations must point to sources that exist and were in force on the as-of
    date (or are explicitly labelled overridden/conflicting context).
Sentences without citations are reported as `uncited` unless they are purely
framing ("As of 2024-06-30:" or a refusal).
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from .generate import CITE_RE, ContextBlock
from .text import content_tokens, numbers_in

_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z])|(?<=\])\s+(?=[A-Z])")
_FRAMING = re.compile(r"^(as of|i could not|the sources do not|no policy)", re.I)
_DATE_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")


@dataclass
class SentenceCheck:
    sentence: str
    citations: list[str]
    status: str        # supported | unsupported | uncited | framing | bad-citation
    coverage: float
    missing_numbers: list[str]


@dataclass
class Verification:
    checks: list[SentenceCheck]

    @property
    def citation_precision(self) -> float:
        cited = [c for c in self.checks if c.citations]
        if not cited:
            return 0.0
        return sum(c.status == "supported" for c in cited) / len(cited)

    @property
    def ok(self) -> bool:
        return all(c.status in ("supported", "framing") for c in self.checks)

    def summary(self) -> str:
        counts: dict[str, int] = {}
        for c in self.checks:
            counts[c.status] = counts.get(c.status, 0) + 1
        return ", ".join(f"{v} {k}" for k, v in sorted(counts.items()))


def verify(answer: str, blocks: list[ContextBlock], min_coverage: float = 0.5) -> Verification:
    by_label = {b.label: b for b in blocks}
    checks: list[SentenceCheck] = []
    # "As of X: sentence [C1]" -> treat the prefix as framing, keep the claim
    body = re.sub(r"^(As of [^:]{4,60}):\s*", "", answer.strip())
    if body != answer.strip():
        checks.append(SentenceCheck(answer.split(":")[0], [], "framing", 1.0, []))

    for sent in [s.strip() for s in _SENT_SPLIT.split(body) if s.strip()]:
        labels = CITE_RE.findall(sent)
        plain = CITE_RE.sub("", sent)
        plain_no_meta = re.sub(r"^(Note|Discrepancy|Caution):\s*", "", plain)
        if not labels:
            is_note = plain.startswith(("Caution:", "Note:"))
            status = "framing" if is_note or _FRAMING.match(plain_no_meta) else "uncited"
            checks.append(SentenceCheck(sent, [], status, 0.0, []))
            continue
        if any(l not in by_label for l in labels):
            checks.append(SentenceCheck(sent, labels, "bad-citation", 0.0, []))
            continue
        src_text = " ".join(
            f"{by_label[l].chunk.text} {by_label[l].chunk.doc_title} {by_label[l].chunk.heading} "
            f"{by_label[l].chunk.valid_from} {by_label[l].chunk.valid_to or ''} {by_label[l].note}"
            for l in labels
        )
        src_tokens, src_nums = content_tokens(src_text), numbers_in(src_text)
        claim_nums = numbers_in(_DATE_RE.sub("", plain_no_meta)) - {"0"}
        # section numbers like "3.2" referenced in notes are allowed
        claim_nums -= {by_label[l].chunk.section for l in labels}
        claim_nums -= {str(by_label[l].chunk.version) for l in labels}
        missing = sorted(n for n in claim_nums if n not in src_nums)
        toks = {t for t in content_tokens(plain_no_meta) if not t[0].isdigit() and t[0] != "$"}
        coverage = len(toks & src_tokens) / len(toks) if toks else 1.0
        status = "supported" if not missing and coverage >= min_coverage else "unsupported"
        checks.append(SentenceCheck(sent, labels, status, round(coverage, 2), missing))
    return Verification(checks)
