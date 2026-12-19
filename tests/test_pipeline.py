import json
from datetime import date
from pathlib import Path

from chronorag.conflicts import extract_facts
from chronorag.evaluate import run_eval
from conftest import CORPUS, TODAY


def test_point_in_time_answers(rag):
    assert "$50" in rag.ask("What was the meal per diem in March 2023?", today=TODAY).answer
    assert "$65" in rag.ask("What was the meal per diem in March 2024?", today=TODAY).answer
    assert "$75" in rag.ask("What is the meal per diem?", today=TODAY).answer


def test_amendment_takes_precedence_and_is_labelled(rag):
    a = rag.ask("Could I fly business class on a 9-hour flight in November 2024?", today=TODAY)
    assert "suspended" in a.answer
    statuses = {b.chunk.chunk_id: b.status for b in a.blocks}
    assert statuses["travel-policy@v2#3.2"] == "overridden"
    assert statuses["finance-memo-2024-09@v1#1"] == "in force"


def test_conflict_detected_and_resolved_by_authority(rag):
    a = rag.ask("How long is parental leave?", today=TODAY)
    assert "16 weeks" in a.answer
    assert len(a.conflicts) == 1
    c = a.conflicts[0]
    assert c.winner.doc_id == "leave-policy" and c.loser.doc_id == "employee-handbook"


def test_no_false_conflict_when_documents_agree(rag):
    a = rag.ask("How long was parental leave in 2024?", today=TODAY)
    assert a.conflicts == []


def test_window_warning_when_answer_changed_during_period(rag):
    a = rag.ask("Could I fly business class on a long flight in 2025?", today=TODAY)
    assert any("changed during this period" in w for w in a.warnings)


def test_diff_mode(rag):
    a = rag.ask("What changed in the hotel cap between 2023 and August 2025?", today=TODAY)
    assert a.temporal.mode == "diff"
    assert a.diffs and "$180 → $225" in a.diffs[0].value_changes[0]


def test_explicit_as_of_override(rag):
    a = rag.ask("Can I fly business class?", today=TODAY, as_of=date(2024, 10, 1))
    assert "suspended" in a.answer


def test_every_answer_sentence_is_verified(rag):
    a = rag.ask("How many days do I have to submit an expense report as of June 2024?", today=TODAY)
    assert a.verification.ok
    assert a.verification.citation_precision == 1.0


def test_verifier_catches_hallucinated_numbers(rag):
    from chronorag.verify import verify
    a = rag.ask("What is the meal per diem?", today=TODAY)
    bad = verify("The per diem is $95 per day [C1].", a.blocks)
    assert not bad.ok and bad.checks[0].missing_numbers == ["95"]


def test_to_dict_is_json_serialisable(rag):
    json.dumps(rag.ask("How long is parental leave?", today=TODAY).to_dict(), default=str)


def test_fact_extraction():
    facts = {f.render() for f in extract_facts("Caps are $210 per night; submit within 45 days; 16 weeks leave.")}
    assert facts == {"$210", "45 days", "16 weeks"}


def test_gold_eval_passes(rag):
    m = run_eval(rag, CORPUS.parent / "eval" / "gold.jsonl")
    assert m["all_pass"] == 1.0
