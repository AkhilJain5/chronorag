from datetime import date

from chronorag.documents import load_corpus
from chronorag.timeline import Timeline, build_chunks
from conftest import CORPUS


def tl():
    return Timeline(build_chunks(load_corpus(CORPUS)))


def test_versions_get_contiguous_validity():
    hist = tl().history("travel-policy#2.1")
    assert [c.version for c in hist] == [1, 2, 3]
    assert hist[0].valid_to == date(2023, 12, 31)
    assert hist[1].valid_from == date(2024, 1, 1) and hist[1].valid_to == date(2025, 6, 30)
    assert hist[2].valid_to is None


def test_new_section_has_no_history_before_introduction():
    t = tl()
    assert t.section_at("travel-policy#3.3", date(2024, 6, 1)) == []
    assert t.section_at("travel-policy#3.3", date(2025, 7, 1))


def test_amendment_overrides_only_inside_its_window():
    t = tl()
    inside = t.overrides_on(date(2024, 11, 1))
    assert [(o.amendment.doc_id, o.target.chunk_id) for o in inside] == \
        [("finance-memo-2024-09", "travel-policy@v2#3.2")]
    assert t.overrides_on(date(2024, 9, 14)) == []
    assert t.overrides_on(date(2025, 4, 1)) == []   # memo expired 2025-03-31


def test_exactly_one_version_valid_each_day():
    t = tl()
    for d in [date(2023, 6, 1), date(2024, 1, 1), date(2025, 6, 30), date(2025, 7, 1), date(2026, 12, 17)]:
        assert len(t.section_at("travel-policy#2.2", d)) == 1
