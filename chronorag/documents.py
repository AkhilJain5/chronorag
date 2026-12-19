"""Document loading and structure-aware chunking.

Each source file is Markdown with a small front-matter header:

    ---
    doc_id: travel-policy
    title: Acme Travel & Expense Policy
    version: 2
    effective: 2024-01-01
    type: policy            # policy | amendment | handbook | ...
    authority: 3            # higher wins when documents disagree
    amends: travel-policy#3.2   # (amendments only) comma separated targets
    expires: 2025-03-31     # optional hard end date
    ---

Sections are split on `## ` headings. A heading such as `## 3.2 Air travel class`
yields the stable section key `3.2`, which lets us line up the *same* section
across versions of a document (for timelines and diffs).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

MAX_CHUNK_CHARS = 900


@dataclass
class Document:
    doc_id: str
    title: str
    version: int
    effective: date
    doc_type: str
    authority: int
    amends: list[str]
    expires: date | None
    path: str
    body: str


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    version: int
    section: str
    heading: str
    text: str
    doc_title: str
    doc_type: str
    authority: int
    valid_from: date
    valid_to: date | None = None  # None = still in force
    amends: list[str] = field(default_factory=list)

    @property
    def key(self) -> str:
        """Version-independent identity of the section: `doc_id#section`."""
        return f"{self.doc_id}#{self.section}"

    def is_valid_on(self, d: date) -> bool:
        return self.valid_from <= d and (self.valid_to is None or d <= self.valid_to)

    def validity_label(self) -> str:
        end = self.valid_to.isoformat() if self.valid_to else "present"
        return f"{self.valid_from.isoformat()} → {end}"

    @property
    def is_amendment(self) -> bool:
        return bool(self.amends)


_FM_RE = re.compile(r"^---\s*\n(.*?)\n---\s*\n", re.S)
_HEADING_RE = re.compile(r"^##\s+(.+?)\s*$", re.M)
_SECTION_NUM_RE = re.compile(r"^(\d+(?:\.\d+)*)\.?\s+(.*)$")


def _parse_date(s: str) -> date:
    return date.fromisoformat(s.strip())


def parse_front_matter(raw: str) -> tuple[dict[str, str], str]:
    m = _FM_RE.match(raw)
    if not m:
        raise ValueError("missing front matter")
    meta: dict[str, str] = {}
    for line in m.group(1).splitlines():
        line = line.split(" #", 1)[0].rstrip()  # allow trailing comments
        if not line.strip() or ":" not in line:
            continue
        k, v = line.split(":", 1)
        meta[k.strip()] = v.strip()
    return meta, raw[m.end():]


def load_document(path: Path) -> Document:
    meta, body = parse_front_matter(path.read_text(encoding="utf-8"))
    for required in ("doc_id", "title", "version", "effective"):
        if required not in meta:
            raise ValueError(f"{path.name}: front matter missing '{required}'")
    amends = [a.strip() for a in meta.get("amends", "").split(",") if a.strip()]
    return Document(
        doc_id=meta["doc_id"],
        title=meta["title"],
        version=int(meta["version"]),
        effective=_parse_date(meta["effective"]),
        doc_type=meta.get("type", "policy"),
        authority=int(meta.get("authority", 1)),
        amends=amends,
        expires=_parse_date(meta["expires"]) if meta.get("expires") else None,
        path=str(path),
        body=body,
    )


def load_corpus(directory: str | Path) -> list[Document]:
    paths = sorted(Path(directory).glob("*.md"))
    if not paths:
        raise FileNotFoundError(f"no .md documents in {directory}")
    return [load_document(p) for p in paths]


def _slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")[:40] or "section"


def _split_long(text: str, limit: int = MAX_CHUNK_CHARS) -> list[str]:
    """Split on paragraph boundaries so no chunk greatly exceeds `limit`."""
    if len(text) <= limit:
        return [text]
    parts, cur = [], ""
    for para in re.split(r"\n\s*\n", text):
        if cur and len(cur) + len(para) > limit:
            parts.append(cur.strip())
            cur = ""
        cur += para + "\n\n"
    if cur.strip():
        parts.append(cur.strip())
    return parts


def chunk_document(doc: Document) -> list[Chunk]:
    """Turn a document into section-aligned chunks (validity is set later)."""
    sections: list[tuple[str, str, str]] = []
    matches = list(_HEADING_RE.finditer(doc.body))
    preamble = doc.body[: matches[0].start()] if matches else doc.body
    if preamble.strip().lstrip("#").strip():
        # keep the preamble only if it has real content beyond a title line
        lines = [l for l in preamble.strip().splitlines() if not l.startswith("# ")]
        if "".join(lines).strip():
            sections.append(("0", "Preamble", "\n".join(lines).strip()))
    for i, m in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(doc.body)
        heading_raw = m.group(1)
        text = doc.body[m.end():end].strip()
        num = _SECTION_NUM_RE.match(heading_raw)
        if num:
            section, heading = num.group(1), num.group(2)
        else:
            section, heading = _slug(heading_raw), heading_raw
        if text:
            sections.append((section, heading, text))

    chunks: list[Chunk] = []
    for section, heading, text in sections:
        pieces = _split_long(text)
        for j, piece in enumerate(pieces):
            suffix = f":p{j + 1}" if len(pieces) > 1 else ""
            chunks.append(
                Chunk(
                    chunk_id=f"{doc.doc_id}@v{doc.version}#{section}{suffix}",
                    doc_id=doc.doc_id,
                    version=doc.version,
                    section=section,
                    heading=heading,
                    text=piece,
                    doc_title=doc.title,
                    doc_type=doc.doc_type,
                    authority=doc.authority,
                    valid_from=doc.effective,
                    amends=list(doc.amends),
                )
            )
    return chunks
