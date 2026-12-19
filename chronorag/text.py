"""Shared text utilities: tokenisation, light stemming, sentence splitting."""
from __future__ import annotations

import re

STOPWORDS = frozenset(
    """a an the and or but if of to in on at by for with from as is are was were be been
    being it its this that these those there their they them i me my we our you your
    do does did can could would should will shall may might must have has had not no
    so than then too very what which who whom when where why how all any each into
    about over under also just only up out such per via""".split()
)

_TOKEN_RE = re.compile(r"\$?\d+(?:[.,]\d+)*%?|[a-z]+(?:'[a-z]+)?")
_SENT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z\[\(\"'$0-9])")


def stem(w: str) -> str:
    """A tiny, predictable suffix stripper (good enough for retrieval)."""
    if len(w) <= 4 or w[0].isdigit() or w[0] == "$":
        return w
    for suf in ("ations", "ation", "ments", "ment", "ings", "ing", "ies", "ed", "es", "s"):
        if w.endswith(suf) and len(w) - len(suf) >= 3:
            if suf == "ies":
                return w[: -3] + "y"
            if suf == "es" and not w.endswith(("ses", "xes", "ches", "shes")):
                return w[:-1]
            return w[: -len(suf)]
    return w


def tokenize(text: str, keep_stopwords: bool = False) -> list[str]:
    toks = _TOKEN_RE.findall(text.lower())
    if not keep_stopwords:
        toks = [t for t in toks if t not in STOPWORDS]
    return [stem(t) for t in toks]


def content_tokens(text: str) -> set[str]:
    return {t for t in tokenize(text) if len(t) > 2 or t[0].isdigit() or t[0] == "$"}


def split_sentences(text: str) -> list[str]:
    text = re.sub(r"\s+", " ", text.replace("\n- ", " . ").replace("\n* ", " . ")).strip()
    sents = [s.strip(" .") for s in _SENT_RE.split(text)]
    return [s + ("" if s.endswith((".", "!", "?")) else ".") for s in sents if len(s) > 3]


_NUM_RE = re.compile(r"\$?\d+(?:[.,]\d+)*%?")


def numbers_in(text: str) -> set[str]:
    return {n.replace(",", "").lstrip("$").rstrip("%") for n in _NUM_RE.findall(text)}
