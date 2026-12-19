"""The temporal model: who was in force, when, and who overrides whom.

Rules
-----
1. Versions of the same `doc_id` supersede each other. A version is valid from
   its `effective` date until the day before the next version takes effect
   (or until its own `expires` date, whichever is earlier).
2. Amendments (documents with `amends:` targets) override the targeted
   section *while the amendment is valid*, but only for base versions that
   took effect on or before the amendment. A newer base version issued after
   the amendment is assumed to have absorbed (or rejected) it.
3. A section that disappears in a later version simply stops being valid.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from datetime import date, timedelta

from .documents import Chunk, Document, chunk_document


def build_chunks(docs: list[Document]) -> list[Chunk]:
    """Chunk every document and stamp each chunk with its validity interval."""
    by_id: dict[str, list[Document]] = defaultdict(list)
    for d in docs:
        by_id[d.doc_id].append(d)

    chunks: list[Chunk] = []
    for doc_id, versions in by_id.items():
        versions.sort(key=lambda d: (d.effective, d.version))
        seen = set()
        for i, doc in enumerate(versions):
            if doc.version in seen:
                raise ValueError(f"duplicate version {doc.version} for {doc_id}")
            seen.add(doc.version)
            valid_to = None
            if i + 1 < len(versions):
                valid_to = versions[i + 1].effective - timedelta(days=1)
            if doc.expires and (valid_to is None or doc.expires < valid_to):
                valid_to = doc.expires
            for c in chunk_document(doc):
                c.valid_to = valid_to
                chunks.append(c)
    return chunks


@dataclass
class Override:
    amendment: Chunk
    target: Chunk


class Timeline:
    """Query helpers over the full, versioned chunk set."""

    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        self.by_key: dict[str, list[Chunk]] = defaultdict(list)
        for c in chunks:
            self.by_key[c.key].append(c)
        for lst in self.by_key.values():
            lst.sort(key=lambda c: c.valid_from)

    def valid_on(self, d: date) -> list[Chunk]:
        return [c for c in self.chunks if c.is_valid_on(d)]

    def section_at(self, key: str, d: date) -> list[Chunk]:
        """All chunk pieces of section `key` in force on date `d`."""
        return [c for c in self.by_key.get(key, []) if c.is_valid_on(d)]

    def history(self, key: str) -> list[Chunk]:
        return list(self.by_key.get(key, []))

    def overrides_on(self, d: date) -> list[Override]:
        """Which base sections are overridden by an amendment on date `d`."""
        result = []
        for amend in self.chunks:
            if not amend.is_amendment or not amend.is_valid_on(d):
                continue
            for target_key in amend.amends:
                for base in self.section_at(target_key, d):
                    if base.valid_from <= amend.valid_from:
                        result.append(Override(amendment=amend, target=base))
        return result

    def amendments_for(self, key: str) -> list[Chunk]:
        return [c for c in self.chunks if key in c.amends]

    def changes_between(self, key: str, start: date, end: date) -> list[Chunk]:
        """Versions of `key` that came into force inside (start, end]."""
        return [c for c in self.by_key.get(key, []) if start < c.valid_from <= end]
