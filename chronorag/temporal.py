"""Temporal intent parsing for natural-language questions.

Understands, among others:
  "as of 2024-03-15", "on March 15, 2024", "15 March 2024", "in March 2024",
  "in Q3 2024", "in 2023", "last year", "currently", "today",
  and comparison questions such as
  "what changed in the hotel cap between 2023 and August 2025?"

The result tells the pipeline *which moment* to answer for, and whether the
question names a whole *window* (during which the answer may have changed).
"""
from __future__ import annotations

import calendar
import re
from dataclasses import dataclass
from datetime import date

MONTHS = {m.lower(): i for i, m in enumerate(calendar.month_name) if m}
MONTHS.update({m.lower(): i for i, m in enumerate(calendar.month_abbr) if m})
MONTHS["sept"] = 9
_MON = r"(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"

DIFF_WORDS = re.compile(r"\b(chang\w*|differ\w*|compar\w*|evolv\w*|updat\w*|versus|vs\.?)\b", re.I)


@dataclass
class Period:
    start: date
    end: date
    text: str
    span: tuple[int, int]

    @property
    def is_point(self) -> bool:
        return self.start == self.end


@dataclass
class TemporalQuery:
    question: str          # original question
    clean: str             # question with temporal phrases removed (for retrieval)
    mode: str              # "point" | "diff"
    as_of: date
    window: tuple[date, date] | None
    compare: tuple[date, date] | None
    explicit: bool
    description: str


def _month_end(y: int, m: int) -> date:
    return date(y, m, calendar.monthrange(y, m)[1])


def find_periods(text: str, today: date) -> list[Period]:
    low = text.lower()
    taken: list[tuple[int, int]] = []
    found: list[Period] = []

    def free(a: int, b: int) -> bool:
        return all(b <= s or a >= e for s, e in taken)

    def add(m: re.Match, start: date, end: date):
        a, b = m.span()
        if free(a, b):
            taken.append((a, b))
            found.append(Period(start, end, m.group(0), (a, b)))

    # Most specific patterns first.
    for m in re.finditer(r"\b(\d{4})-(\d{2})-(\d{2})\b", low):
        d = date(int(m[1]), int(m[2]), int(m[3]))
        add(m, d, d)
    for m in re.finditer(rf"\b{_MON}\.?\s+(\d{{1,2}})(?:st|nd|rd|th)?,?\s+(\d{{4}})\b", low):
        d = date(int(m[3]), MONTHS[m[1][:3]], int(m[2]))
        add(m, d, d)
    for m in re.finditer(rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+{_MON}\.?,?\s+(\d{{4}})\b", low):
        d = date(int(m[3]), MONTHS[m[2][:3]], int(m[1]))
        add(m, d, d)
    for m in re.finditer(rf"\b{_MON}\.?,?\s+(\d{{4}})\b", low):
        y, mo = int(m[2]), MONTHS[m[1][:3]]
        add(m, date(y, mo, 1), _month_end(y, mo))
    for m in re.finditer(r"\b(?:q([1-4])\s*(\d{4})|(\d{4})\s*q([1-4]))\b", low):
        q, y = (int(m[1]), int(m[2])) if m[1] else (int(m[4]), int(m[3]))
        add(m, date(y, 3 * q - 2, 1), _month_end(y, 3 * q))
    for m in re.finditer(r"\b(?:early|mid|late)[- ](\d{4})\b", low):
        y = int(m[1])
        part = m[0].split()[0].split("-")[0]
        rng = {"early": (1, 4), "mid": (5, 8), "late": (9, 12)}[part]
        add(m, date(y, rng[0], 1), _month_end(y, rng[1]))
    for m in re.finditer(r"\b(19\d{2}|20\d{2})\b", low):
        y = int(m[1])
        add(m, date(y, 1, 1), date(y, 12, 31))
    for m in re.finditer(r"\blast year\b", low):
        add(m, date(today.year - 1, 1, 1), date(today.year - 1, 12, 31))
    for m in re.finditer(r"\bthis year\b", low):
        add(m, date(today.year, 1, 1), today)
    for m in re.finditer(r"\b(currently|current|right now|now|today|at present|presently)\b", low):
        add(m, today, today)

    found.sort(key=lambda p: p.span[0])
    return found


_CONNECTORS = r"\b(as of|as at|in effect on|effective|back in|during|between|from|since|until|before|after|in|on|at|for|and|to)\s*$"


def _strip_periods(text: str, periods: list[Period]) -> str:
    out = text
    for p in sorted(periods, key=lambda p: -p.span[0]):
        a, b = p.span
        head = re.sub(_CONNECTORS, "", out[:a], flags=re.I)
        out = head + " " + out[b:]
    return re.sub(r"\s+", " ", out).strip(" ,?") + "?"


def parse(question: str, today: date) -> TemporalQuery:
    periods = find_periods(question, today)
    clean = _strip_periods(question, periods) if periods else question

    if len(periods) >= 2 and DIFF_WORDS.search(question):
        a, b = periods[0], periods[1]
        d1, d2 = min(a.end, today), min(b.end, today)
        if d1 > d2:
            d1, d2 = d2, d1
        return TemporalQuery(question, clean, "diff", d2, None, (d1, d2), True,
                             f"comparing {d1.isoformat()} with {d2.isoformat()}")
    if len(periods) == 1 and DIFF_WORDS.search(question) and re.search(r"\bsince\b", question, re.I):
        d1 = min(periods[0].end, today)
        return TemporalQuery(question, clean, "diff", today, None, (d1, today), True,
                             f"comparing {d1.isoformat()} with today ({today.isoformat()})")

    if periods:
        p = periods[0]
        before = re.search(r"\bbefore\s*$", question[: p.span[0]], re.I)
        if before:
            from datetime import timedelta
            d = p.start - timedelta(days=1)
            return TemporalQuery(question, clean, "point", d, None, None, True,
                                 f"as of {d.isoformat()} (just before {p.text})")
        end = min(p.end, today)
        if p.is_point:
            desc = f"as of {end.isoformat()}"
            return TemporalQuery(question, clean, "point", end, None, None, True, desc)
        desc = f"as of {end.isoformat()} (end of '{p.text}', window {p.start.isoformat()} → {end.isoformat()})"
        return TemporalQuery(question, clean, "point", end, (p.start, end), None, True, desc)

    return TemporalQuery(question, question, "point", today, None, None, False,
                         f"as of today ({today.isoformat()})")
