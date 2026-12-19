"""Evaluation harness.

Each line of gold.jsonl:
  {"q": "...", "today": "2026-12-17",
   "expect_chunk": "travel-policy@v1#2.1",        # must be a governing source
   "expect_in_answer": ["$50"],                     # all must appear
   "forbid_in_answer": ["$65"],                     # none may appear
   "expect_conflict": true/false,                   # optional
   "expect_mode": "diff"}                           # optional

Metrics
  governing@k   gold chunk is retrieved AND treated as in force (not overridden)
  answer_acc    expected facts present and forbidden (stale) facts absent
  temporal_ok   every cited source was valid on the as-of date (or diff endpoints)
  conflict_acc  conflict flag matches expectation (where specified)
  cite_prec     share of cited sentences that pass verification
"""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path

from .generate import CITE_RE


def run_eval(rag, gold_path: Path, verbose: bool = False) -> dict:
    rows = [json.loads(l) for l in gold_path.read_text().splitlines() if l.strip()]
    tot = {"governing": 0, "answer": 0, "temporal": 0, "conflict": 0, "conflict_n": 0,
           "cite_prec": 0.0, "mode": 0}
    failures = []
    for r in rows:
        today = date.fromisoformat(r.get("today", "2026-12-17"))
        ans = rag.ask(r["q"], today=today)
        labels = {b.label: b for b in ans.blocks}
        governing_ids = {b.chunk.chunk_id for b in ans.blocks if b.status == "in force"}

        g_ok = r.get("expect_chunk") is None or r["expect_chunk"] in governing_ids
        low = ans.answer.lower()
        a_ok = all(e.lower() in low for e in r.get("expect_in_answer", [])) and \
            not any(f.lower() in low for f in r.get("forbid_in_answer", []))
        dates = [ans.temporal.as_of] if ans.temporal.mode == "point" else list(ans.temporal.compare)
        cited = {l for l in CITE_RE.findall(ans.answer) if l in labels}
        t_ok = all(any(labels[l].chunk.is_valid_on(d) for d in dates) for l in cited)
        c_ok = True
        if "expect_conflict" in r:
            tot["conflict_n"] += 1
            c_ok = bool(ans.conflicts) == r["expect_conflict"]
            tot["conflict"] += c_ok
        m_ok = ans.temporal.mode == r.get("expect_mode", ans.temporal.mode)

        tot["governing"] += g_ok
        tot["answer"] += a_ok
        tot["temporal"] += t_ok
        tot["mode"] += m_ok
        tot["cite_prec"] += ans.verification.citation_precision if ans.verification else 0
        ok = g_ok and a_ok and t_ok and c_ok and m_ok
        if not ok:
            failures.append((r, ans, dict(governing=g_ok, answer=a_ok, temporal=t_ok,
                                          conflict=c_ok, mode=m_ok)))
        if verbose:
            print(f"{'PASS' if ok else 'FAIL'}  {r['q']}\n      → {ans.answer[:160]}")

    n = len(rows)
    metrics = {
        "n": n,
        "governing@k": tot["governing"] / n,
        "answer_acc": tot["answer"] / n,
        "temporal_ok": tot["temporal"] / n,
        "conflict_acc": tot["conflict"] / tot["conflict_n"] if tot["conflict_n"] else None,
        "mode_acc": tot["mode"] / n,
        "cite_prec": tot["cite_prec"] / n,
        "all_pass": (n - len(failures)) / n,
    }
    print("\nChronoRAG evaluation")
    print("-" * 34)
    for k, v in metrics.items():
        print(f"{k:>14}: {v:.3f}" if isinstance(v, float) else f"{k:>14}: {v}")
    for r, ans, flags in failures:
        bad = [k for k, v in flags.items() if not v]
        print(f"\nFAIL [{', '.join(bad)}] {r['q']}\n  answer: {ans.answer}")
    return metrics
