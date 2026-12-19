"""Bundle data/corpus/*.md and data/eval/gold.jsonl into web/data/corpus.json.

The web app loads its sample documents and test questions from that one file.
Run this after editing anything in data/:

    python scripts/build_web_corpus.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    docs = [{"name": p.name, "raw": p.read_text(encoding="utf-8")}
            for p in sorted((ROOT / "data" / "corpus").glob("*.md"))]
    gold = [json.loads(line) for line in
            (ROOT / "data" / "eval" / "gold.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    out = ROOT / "web" / "data" / "corpus.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"docs": docs, "gold": gold}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"wrote {out.relative_to(ROOT)}: {len(docs)} documents, {len(gold)} test questions")


if __name__ == "__main__":
    main()
