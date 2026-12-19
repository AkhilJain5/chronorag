"""Command-line interface.

    chronorag ask "What was the hotel cap in March 2024?"
    chronorag ask "How long is parental leave?" --json
    chronorag ask "Can I fly business class?" --as-of 2024-11-01
    chronorag timeline travel-policy#2.2
    chronorag chat
    chronorag eval
    chronorag serve --port 8000
"""
from __future__ import annotations

import argparse
import json
import sys
import textwrap
from datetime import date
from pathlib import Path

DEFAULT_CORPUS = Path(__file__).resolve().parent.parent / "data" / "corpus"

BOLD, DIM, YEL, RED, GRN, CYN, RST = "\033[1m", "\033[2m", "\033[33m", "\033[31m", "\033[32m", "\033[36m", "\033[0m"


def _c(s: str, code: str, on: bool) -> str:
    return f"{code}{s}{RST}" if on else s


def print_answer(ans, color: bool, show_sources: bool = True) -> None:
    w = 92
    print(_c(f"⏱  {ans.temporal.description}  ·  mode={ans.temporal.mode}  ·  generator={ans.generator}", DIM, color))
    print()
    print(textwrap.fill(ans.answer, w))
    if ans.conflicts:
        print()
        for cf in ans.conflicts:
            print(_c("⚠ conflict: ", YEL, color) + textwrap.fill(cf.describe(), w - 12,
                                                              subsequent_indent=" " * 12))
    for wmsg in ans.warnings:
        print(_c("⚠ ", YEL, color) + textwrap.fill(wmsg, w - 2, subsequent_indent="  "))
    if show_sources and ans.blocks:
        print("\n" + _c("Sources", BOLD, color))
        for b in ans.blocks:
            tag = {"in force": GRN, "overridden": RED}.get(b.status, YEL)
            c = b.chunk
            print(f"  [{b.label}] {c.doc_title} v{c.version} §{c.section} {c.heading}"
                  f"  {_c(c.validity_label(), DIM, color)}  {_c(b.status, tag, color)}")
            if b.note:
                print(_c(f"        {b.note}", DIM, color))
    if ans.verification:
        v = ans.verification
        mark = _c("✓", GRN, color) if v.ok else _c("✗", RED, color)
        print(f"\n{mark} citation check: {v.summary()}")
        for chk in v.checks:
            if chk.status not in ("supported", "framing"):
                extra = f" missing numbers {chk.missing_numbers}" if chk.missing_numbers else ""
                print(_c(f"    {chk.status}: {chk.sentence[:80]}…{extra}", RED, color))


def cmd_ask(args, rag) -> None:
    as_of = date.fromisoformat(args.as_of) if args.as_of else None
    today = date.fromisoformat(args.today) if args.today else None
    ans = rag.ask(args.question, k=args.k, today=today, as_of=as_of)
    if args.json:
        print(json.dumps(ans.to_dict(), indent=2, default=str))
    else:
        print_answer(ans, color=sys.stdout.isatty())


def cmd_timeline(args, rag) -> None:
    hist = rag.timeline.history(args.key)
    if not hist:
        keys = sorted(rag.timeline.by_key)
        sys.exit(f"unknown section '{args.key}'. Known: {', '.join(keys)}")
    color = sys.stdout.isatty()
    print(_c(f"Timeline for {args.key}", BOLD, color))
    for c in hist:
        print(f"\n  v{c.version}  {_c(c.validity_label(), CYN, color)}  {c.heading}")
        print(textwrap.indent(textwrap.fill(c.text, 84), "      "))
    for a in rag.timeline.amendments_for(args.key):
        print(f"\n  {_c('AMENDED', YEL, color)} by {a.doc_title}  {_c(a.validity_label(), CYN, color)}")
        print(textwrap.indent(textwrap.fill(a.text, 84), "      "))


def cmd_chat(args, rag) -> None:
    print("ChronoRAG chat — ask about the corpus; include dates like 'in March 2024'. Ctrl-D to quit.")
    while True:
        try:
            q = input("\n? ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if q:
            print_answer(rag.ask(q, k=args.k), color=sys.stdout.isatty())


def cmd_eval(args, rag) -> None:
    from .evaluate import run_eval
    run_eval(rag, Path(args.gold), verbose=args.verbose)


def cmd_serve(args, rag) -> None:
    import uvicorn

    from .server import create_app
    uvicorn.run(create_app(rag), host=args.host, port=args.port)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="chronorag", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--corpus", default=str(DEFAULT_CORPUS), help="folder of .md documents")
    p.add_argument("--generator", choices=["auto", "claude", "extractive"], default="auto")
    p.add_argument("--embedder", choices=["auto", "st", "hashing"], default="auto")
    sub = p.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("ask", help="ask one question")
    a.add_argument("question")
    a.add_argument("--as-of", help="force the as-of date (YYYY-MM-DD)")
    a.add_argument("--today", help="pretend today is this date (YYYY-MM-DD)")
    a.add_argument("-k", type=int, default=6)
    a.add_argument("--json", action="store_true")

    t = sub.add_parser("timeline", help="show every version of a section")
    t.add_argument("key", help="doc_id#section, e.g. travel-policy#2.2")

    c = sub.add_parser("chat", help="interactive session")
    c.add_argument("-k", type=int, default=6)

    e = sub.add_parser("eval", help="run the gold evaluation set")
    e.add_argument("--gold", default=str(DEFAULT_CORPUS.parent / "eval" / "gold.jsonl"))
    e.add_argument("-v", "--verbose", action="store_true")

    s = sub.add_parser("serve", help="run the HTTP API (needs chronorag[server])")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)

    args = p.parse_args(argv)
    from .pipeline import ChronoRAG

    gen = "extractive" if args.cmd == "eval" and args.generator == "auto" else args.generator
    rag = ChronoRAG.from_dir(args.corpus, embedder=args.embedder, generator=gen)
    {"ask": cmd_ask, "timeline": cmd_timeline, "chat": cmd_chat,
     "eval": cmd_eval, "serve": cmd_serve}[args.cmd](args, rag)


if __name__ == "__main__":
    main()
