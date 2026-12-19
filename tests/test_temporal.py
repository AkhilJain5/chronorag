from datetime import date

import pytest

from chronorag.temporal import parse

T = date(2026, 12, 17)


@pytest.mark.parametrize("q,as_of,window", [
    ("What was the per diem on 2024-03-15?", date(2024, 3, 15), None),
    ("What was the per diem on March 15, 2024?", date(2024, 3, 15), None),
    ("What was the per diem on 15 March 2024?", date(2024, 3, 15), None),
    ("What was the per diem in March 2024?", date(2024, 3, 31), (date(2024, 3, 1), date(2024, 3, 31))),
    ("What was the per diem in Q3 2024?", date(2024, 9, 30), (date(2024, 7, 1), date(2024, 9, 30))),
    ("What was the per diem in 2023?", date(2023, 12, 31), (date(2023, 1, 1), date(2023, 12, 31))),
    ("What was the per diem last year?", date(2025, 12, 31), (date(2025, 1, 1), date(2025, 12, 31))),
    ("What is the per diem currently?", T, None),
    ("What is the per diem?", T, None),
    ("What was the per diem before July 2025?", date(2025, 6, 30), None),
])
def test_point_parsing(q, as_of, window):
    tq = parse(q, T)
    assert tq.mode == "point"
    assert tq.as_of == as_of
    assert tq.window == window
    assert "2024" not in tq.clean and "2023" not in tq.clean


def test_future_dates_are_capped_at_today():
    assert parse("What is the per diem in 2030?", T).as_of == T


def test_diff_parsing():
    tq = parse("What changed in the hotel cap between 2023 and August 2025?", T)
    assert tq.mode == "diff"
    assert tq.compare == (date(2023, 12, 31), date(2025, 8, 31))
    assert tq.clean.lower().startswith("what changed in the hotel cap")


def test_since_diff():
    tq = parse("How has the per diem changed since 2023?", T)
    assert tq.mode == "diff" and tq.compare == (date(2023, 12, 31), T)
