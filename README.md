<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo/wordmark-dark.svg">
    <img src="assets/logo/wordmark-light.svg" alt="ChronoRAG" height="88">
  </picture>
</p>

<p align="center"><b>Retrieval-augmented generation that knows what date it is.</b></p>

<p align="center">Point-in-time answers · Amendment overrides · Conflict detection · Verified citations</p>

---

ChronoRAG is a **retrieval-augmented generation (RAG) system that understands time.**
It answers questions about documents that get revised, amended and contradicted, for any date you ask about. It shows which version was in force, what overrode it, and which sources disagree. It also checks that every sentence of the answer is backed by a source.

![ChronoRAG answering a question about November 2024](docs/screenshots/ask.png)

The project contains two implementations of the same engine:

| | Python package (`chronorag/`) | Web app (`web/`) |
|---|---|---|
| Use it as | CLI, Python library, HTTP API | Browser app with a full UI |
| Answers written by | Claude via the Anthropic API, or offline extractive mode | Instant extractive mode (Claude inside claude.ai) |
| Install | `pip install -e .` | Nothing: static files |
| Tests | 30 pytest tests | 29 Node tests |

Both run the same 25-question evaluation set and both pass all 25.

---

## Contents

1. [What is RAG?](#1-what-is-rag)
2. [Why ordinary RAG fails on changing documents](#2-why-ordinary-rag-fails-on-changing-documents)
3. [How ChronoRAG works](#3-how-chronorag-works)
4. [Features](#4-features)
5. [Repository layout](#5-repository-layout)
6. [Quick start](#6-quick-start)
7. [Adding your own documents](#7-adding-your-own-documents)
8. [Evaluation and tests](#8-evaluation-and-tests)
9. [Technical details](#9-technical-details)
10. [Limitations and roadmap](#10-limitations-and-roadmap)

---

## 1. What is RAG?

A large language model (LLM) only knows what was in its training data. It doesn't know your company's policies, your contracts or last week's update, and when asked anyway it may invent a plausible answer.

**Retrieval-augmented generation** fixes this by giving the model the relevant text at question time:

```mermaid
flowchart LR
    Q[Question] --> R[Retrieve<br/>find relevant passages]
    D[(Your documents<br/>split into chunks<br/>and indexed)] --> R
    R --> A[Augment<br/>put passages in the prompt]
    A --> G[Generate<br/>LLM writes an answer<br/>citing the passages]
    G --> Ans[Answer + sources]
```

1. **Index (done once).** Documents are split into chunks (usually by section or paragraph). Each chunk is indexed for keyword search and turned into a vector (an *embedding*) so that chunks with similar meaning sit close together.
2. **Retrieve.** The question is searched against the index, and the top-k most relevant chunks come back.
3. **Augment.** Those chunks are pasted into the prompt as numbered sources.
4. **Generate.** The LLM answers using only those sources and cites them.

The result is grounded in your own documents, can be checked against its sources, and stays current without retraining the model.

## 2. Why ordinary RAG fails on changing documents

Real knowledge bases change. Take a company's travel policy:

- **v1 (2023):** the meal allowance is $50.
- **v2 (2024):** it becomes $65.
- **v3 (July 2025):** it becomes $75.
- **A finance memo (Sept 2024 to March 2025):** business class is suspended for six months.
- **The employee handbook:** never updated, so it still quotes old figures.

All three policy versions look almost identical to a search engine, so a naive RAG system:

- retrieves **all versions at once** and may quote the out-of-date $50 as if it applied today;
- has **no idea the memo was temporary**, or that it overrides one section;
- **can't tell** that the handbook contradicts the policy, or which one wins;
- can't answer **"what was the rule in March 2024?"** or **"what changed since 2023?"**

ChronoRAG treats time, precedence and provenance as part of the retrieval model.

## 3. How ChronoRAG works

```mermaid
flowchart TD
    Q["Question<br/>'Could I fly business class in November 2024?'"] --> T
    T["1 · Temporal parsing<br/>→ as-of date 2024-11-30, window Nov 2024"] --> S
    I[("Index<br/>chunks stamped with<br/>valid_from → valid_to")] --> S
    S["2 · Hybrid retrieval<br/>BM25 + embeddings, fused with RRF<br/>filtered to chunks in force on the as-of date"] --> O
    O["3 · Amendment overrides<br/>memo replaces §3.2 → mark §3.2 'overridden'"] --> C
    C["4 · Conflict detection<br/>align figures across documents<br/>higher authority, then newer, wins"] --> G
    G["5 · Generation<br/>Claude (or extractive fallback)<br/>with labelled, dated sources"] --> V
    V["6 · Citation verification<br/>every number and claim checked<br/>against its cited source"] --> A[Answer + sources + warnings + checks]
```

### Step 0: Ingestion and the timeline
`chronorag/documents.py`, `chronorag/timeline.py` · `web/js/engine.js` (documents, timeline)

Each document is a Markdown file with a short header (`doc_id`, `version`, `effective` date, `authority`, and for amendments `amends` and `expires`). It's split into chunks at `## ` headings. A heading such as `## 3.2 Air travel class` gives the stable key `travel-policy#3.2`, so the *same section* lines up across versions.

Each chunk is then stamped with a **validity interval**. A version is in force from its effective date until the day before the next version starts, or until its `expires` date. Every piece of text therefore knows when it was true:

```
travel-policy v2 §3.2   2024-01-01 → 2025-06-30
finance memo §1         2024-09-15 → 2025-03-31   (amends travel-policy#3.2)
```

### Step 1: Temporal query parsing
`chronorag/temporal.py`

Rule-based parsing (no LLM needed) turns date phrases into an **as-of date**:

| Phrase | Result |
|---|---|
| `on 2024-03-15`, `March 15, 2024`, `15 March 2024` | that day |
| `in March 2024`, `in Q3 2024`, `in 2023`, `last year` | the end of that period, plus a *window* |
| `before July 2025` | 2025-06-30 |
| `currently`, `today`, or no date | today |
| `between 2023 and August 2025` + "changed" | **comparison mode** between the two dates |

The date phrase is then removed from the search text so it doesn't skew retrieval.

### Step 2: Hybrid, time-filtered retrieval
`chronorag/index.py`

Two retrievers run side by side:

- **BM25** (lexical), the classic search-engine ranking. It rewards rare words the question shares with a chunk.
- **Dense vectors** (semantic). These use `sentence-transformers` if installed; otherwise a built-in hashed TF-IDF embedder over word n-grams and character trigrams, which needs no model download.

The two rankings are merged with **Reciprocal Rank Fusion (RRF)**, so a chunk that ranks well in both comes out on top. A small synonym table expands the query (`PTO` → `annual leave`, `per diem` → `meal allowance`).

The key step: **only chunks valid on the as-of date are searchable.** An old or future version can't leak into the answer.

### Step 3: Amendment overrides
`chronorag/timeline.py` (`overrides_on`)

If an amendment is valid on the as-of date and targets a retrieved section, the amendment is pulled in and ranked first, and the base section is marked **overridden**. The base section is still shown, labelled, so the answer can explain why the normal rule didn't apply. An amendment only overrides base versions issued *before* it; a newer base version is assumed to have absorbed it.

### Step 4: Conflict detection and precedence
`chronorag/conflicts.py`

Quantities are extracted from each chunk (`$210`, `45 days`, `16 weeks`, `20%`, `500 km`) together with the words around them. Two documents **conflict** when:

1. they state different values in the same unit;
2. their claims are each other's **best-aligned counterpart** across the two documents (IDF-weighted word overlap, checked in both directions);
3. the claims are relevant to the question.

Rule 2 is what stops false alarms: the handbook's "20 days of annual leave" is not flagged against the policy's "5 days of carryover", because the policy also says "20 days of annual leave" and that is the real match.

The winner is the document with the higher `authority`, then the more recent one. The loser stays in the context, labelled **conflicting**, so nothing is silently hidden.

### Step 5: Generation
`chronorag/generate.py`

The sources are rendered as numbered blocks with their version, validity interval, authority and status:

```
[C2] Acme Travel & Expense Policy v2, §3.2 Air travel class
    in force: 2024-01-01 → 2025-06-30 | authority 3 | status: OVERRIDDEN — superseded by Finance Memo [C1]
    Economy class is required for flights shorter than 8 hours. ...
```

- **Claude generator:** a system prompt tells the model to answer for the as-of date, prefer amendments over overridden text, mention discrepancies, and cite every sentence.
- **Extractive generator:** deterministic and offline. It picks the best-supported sentences from the governing sources. It's used for tests and evaluation, and as an automatic fallback if the API call fails.

**Comparison mode** takes a separate path. It aligns the same section across the two dates and reports figure changes (`$180 → $225`), added and removed text, and any amendment active in between.

### Step 6: Citation verification
`chronorag/verify.py`

After generation, every sentence is checked:

- **every number** it states must appear in the source(s) it cites (catches `$95 [C1]` when C1 says `$75`);
- **at least half of its content words** must be covered by the cited sources;
- **every citation** must point to a real source.

Each sentence is reported as `supported`, `unsupported`, `uncited`, `bad-citation` or `framing`.

> **Design principle:** steps 0 to 4 are plain, testable logic over dates and rules. The language model only *phrases* the answer, and step 6 checks what it wrote. The code decides what was true; the AI explains it.

## 4. Features

| Feature | Python | Web |
|---|:-:|:-:|
| Point-in-time answers ("in March 2024", "before July 2025") | ✓ | ✓ |
| Amendment overrides with expiry dates | ✓ | ✓ |
| Cross-document conflict detection with precedence | ✓ | ✓ |
| "Changed during this period" warnings | ✓ | ✓ |
| Version comparison with figure changes | ✓ | ✓ (word-level highlighting) |
| Per-sentence citation verification | ✓ | ✓ |
| Hybrid BM25 + vector retrieval with RRF | ✓ | ✓ |
| Claude-written answers | ✓ (API key) | ✓ (inside claude.ai) |
| Section history explorer | `timeline` command | Timeline view |
| Document library with PDF / Word / Markdown upload | – | ✓ |
| Saved question history | – | ✓ |
| Evaluation scorecard and custom tests | `eval` command | Scorecard view |
| HTTP API | ✓ (FastAPI) | – |

<details>
<summary>More screenshots</summary>

**Comparison between two dates:**

![Version comparison](docs/screenshots/compare.png)

**A stale handbook flagged as conflicting:**

![Conflict detection](docs/screenshots/conflict.png)

**Section timeline:**

![Section timeline](docs/screenshots/timeline.png)

**Document library (dark mode):**

![Library in dark mode](docs/screenshots/library-dark.png)

</details>

## 5. Repository layout

```
.
├── chronorag/                  Python package: the RAG engine
│   ├── text.py                 tokenising, stemming, sentence splitting
│   ├── documents.py            front-matter parsing, section-aligned chunking
│   ├── timeline.py             validity intervals, version history, amendment overrides
│   ├── temporal.py             natural-language date parsing, comparison detection
│   ├── index.py                BM25, embedders, Reciprocal Rank Fusion, query expansion
│   ├── conflicts.py            figure extraction, claim alignment, precedence
│   ├── generate.py             context rendering, Claude generator, extractive generator
│   ├── verify.py               per-sentence citation verification
│   ├── pipeline.py             orchestration: point-in-time Q&A and comparison mode
│   ├── evaluate.py             evaluation metrics over the gold set
│   ├── cli.py                  command line: ask · timeline · chat · eval · serve
│   ├── server.py               FastAPI HTTP API
│   └── __main__.py             enables `python -m chronorag`
├── web/                        Browser app (static, no build step)
│   ├── index.html              markup
│   ├── css/styles.css          styles (light and dark themes)
│   ├── js/engine.js            the RAG engine, ported to JavaScript
│   ├── js/app.js               UI, storage, uploads, views
│   ├── data/corpus.json        sample documents + test set (generated)
│   └── tests/engine.test.js    Node tests incl. the gold set
├── data/
│   ├── corpus/                 sample versioned documents (Markdown)
│   └── eval/gold.jsonl         25 evaluation questions with expected answers
├── tests/                      Python tests (pytest)
├── scripts/
│   ├── build_web_corpus.py     rebuilds web/data/corpus.json from data/
│   └── make_logo.py            regenerates the logo SVGs
├── assets/logo/                logo, wordmarks, app icons, social preview image
├── docs/screenshots/           images used in this README
├── .github/workflows/          CI tests and GitHub Pages deployment
├── pyproject.toml              Python packaging and optional extras
├── requirements.txt            core runtime dependency
└── LICENSE
```

## 6. Quick start

### Web app

The web app is static files. It must be served over HTTP (not opened as a `file://` path), because it loads `data/corpus.json`:

```bash
python -m http.server 8000 --directory web
# open http://localhost:8000
```

**Hosting on GitHub Pages:** in your repository go to **Settings → Pages → Source: GitHub Actions**. The included workflow `.github/workflows/pages.yml` publishes `web/` on every push to `main`.

When run outside claude.ai, the web app uses Instant (extractive) answers and saves your documents, tests and history in your browser's local storage.

### Python CLI

```bash
pip install -e ".[dev]"           # core needs only numpy

chronorag ask "What was the meal per diem in March 2023?"
chronorag ask "How long is parental leave?"              # flags the stale handbook
chronorag ask "Can I fly business class?" --as-of 2024-11-01
chronorag ask "What changed in the hotel cap between 2023 and August 2025?"
chronorag ask "How long is parental leave?" --json        # full structured output
chronorag timeline travel-policy#3.2                      # every version + amendments
chronorag chat                                            # interactive session
chronorag eval -v                                         # run the gold set
```

`python -m chronorag ...` works without installing. Set `CHRONORAG_TODAY=YYYY-MM-DD` to pin "today" for reproducible demos.

### Claude-written answers

```bash
pip install -e ".[llm]"
export ANTHROPIC_API_KEY=sk-ant-...
export CHRONORAG_MODEL=claude-sonnet-5-5        # optional
chronorag ask "Could I fly business class to Tokyo in 2025?"
```

`--generator extractive` forces offline mode. If the API call fails, ChronoRAG falls back to extractive mode and says so.

### Better embeddings

```bash
pip install -e ".[dense]"     # uses sentence-transformers/all-MiniLM-L6-v2 automatically
```

### HTTP API

```bash
pip install -e ".[server]"
chronorag serve --port 8000
curl -s localhost:8000/ask -H 'content-type: application/json' \
  -d '{"question": "What was the hotel cap in 2024?"}'
```

Endpoints: `POST /ask`, `GET /timeline/{doc_id}/{section}`, `GET /sections`, `GET /health`.

## 7. Adding your own documents

Each version of a document is its own Markdown file:

```markdown
---
doc_id: refund-policy            # same id for every version
title: Refund Policy
version: 2
effective: 2025-04-01            # date this version took effect
type: policy                     # policy | amendment | handbook | ...
authority: 3                     # higher wins when documents disagree
# amendments only:
# amends: refund-policy#2, refund-policy#3
# expires: 2025-09-30
---
## 1 Refund window
Customers can request a refund within 30 days.

## 2 Refund method
Refunds are paid to the original payment method.
```

- To revise a document, **add a new file** with the same `doc_id`, a higher `version` and a later `effective` date. Never edit the old one; the timeline is computed automatically.
- Number your section headings (`## 4.2 ...`) so the same section lines up across versions.
- For the Python version, point the CLI at a folder: `chronorag --corpus path/to/docs ask "..."`.
- For the web app, use the **Library** view. You can create documents there, or upload `.md`, `.txt`, `.pdf` or `.docx` files. It suggests section headings, and you fill in the header fields.
- After changing `data/corpus/`, run `python scripts/build_web_corpus.py` to refresh the web app's sample data.

**Good real-world sources** are anything with versions and amendments: RBI master directions and circulars, income-tax or GST rules across budget years, SEBI regulations, eCFR point-in-time regulations, archived terms of service, college rules across academic years, or software documentation across releases.

## 8. Evaluation and tests

`data/eval/gold.jsonl` holds 25 questions, each with the source version that must govern the answer, facts that must appear, and out-of-date facts that must **not** appear. The set deliberately includes traps:

- old versions that match the question's wording better than the current one;
- an amendment that applies for only part of a year;
- an expired memo;
- a handbook that agrees with the policy in 2024 but conflicts with it after 2025.

| Metric | What it checks | Score |
|---|---|---|
| governing@k | the correct version was retrieved and treated as in force | 100% |
| answer accuracy | expected facts present, stale facts absent | 100% |
| temporal validity | every cited source was in force on the as-of date | 100% |
| conflict accuracy | conflicts flagged exactly when expected, including true negatives | 100% |
| citation precision | share of cited sentences that pass verification | 100% |

Run the tests:

```bash
pytest                                     # Python: 30 tests, including the gold set
node --test web/tests/engine.test.js       # JavaScript: 29 tests, including the gold set
```

Both suites run on every push via `.github/workflows/tests.yml`. The workflow also checks that `web/data/corpus.json` is up to date with `data/`.

## 9. Technical details

**BM25** scores a chunk *d* for query terms *q* as
`Σ idf(q) · f(q,d)·(k₁+1) / (f(q,d) + k₁·(1 − b + b·|d|/avgdl))`, with k₁ = 1.4 and b = 0.75. Headings are repeated in the indexed text to weight document structure.

**Hashed embeddings.** Word unigrams, word bigrams and character trigrams are hashed into 4,096 signed dimensions, weighted by sub-linear TF × IDF, and L2-normalised. Similarity is the dot product. Character trigrams let "reimburse" match "reimbursement" where BM25 can't.

**Reciprocal Rank Fusion:** `score(d) = Σᵣ 1 / (60 + rankᵣ(d))` over the BM25 and dense rankings (top 50 each). RRF needs no score calibration between the two retrievers.

**Conflict alignment.** The two claims must use the same unit and have Jaccard word overlap ≥ 0.25. Then each claim's best match in the other document, by IDF-weighted containment, must be the other claim, in both directions. Both claims must also cover at least half of the question's IDF-weighted vocabulary.

**Verification.** Numbers are normalised (`$1,200` → `1200`). Dates, the cited section numbers and version numbers are excluded from the number check. Content-word coverage uses the same light stemmer as retrieval.

**Two implementations, one behaviour.** `web/js/engine.js` is a line-by-line port of the Python modules. Dates are ISO strings in both, so string comparison equals chronological comparison. Both run the same gold set in CI to prevent drift.

## 10. Limitations and roadmap

**Current limitations**

- Conflict detection covers **quantitative** claims (money, durations, percentages, distances). Non-numeric contradictions ("must" vs "may") are not detected.
- Date parsing is English-only and rule-based.
- The sample corpus is small and fictional. For large collections, use the `[dense]` embeddings and a vector database.
- The web app's PDF and Word import extracts plain text; tables and complex layouts may need cleanup in the editor.

**Roadmap ideas**

- LLM-based claim extraction (subject, attribute, value) for non-numeric contradictions.
- An NLI (entailment) model in place of token coverage for verification.
- A persistent vector store (pgvector, Qdrant, LanceDB) with `valid_from` and `valid_to` as filterable metadata.
- Automatic version metadata from file names or document properties during import.
- Clarifying questions when an answer changed inside the requested window ("before or after 1 July?").

## The logo

The mark shows three rows of document-version bars sliced by a red **as-of cursor**. In each row, the version in force at that moment is lit and the others are dim: the core idea of ChronoRAG in one picture. Files are in `assets/logo/`:

| File | Use |
|---|---|
| `icon.svg`, `icon-512.png`, `icon-192.png` | app icon, avatar, favicon |
| `wordmark-light.svg` / `wordmark-dark.svg` | logo with name, for light / dark backgrounds |
| `social-preview.png` (1280×640) | GitHub social preview: **Settings → General → Social preview** |

## License

ChronoRAG is proprietary software. All rights reserved.

The source code is publicly available for viewing and evaluation purposes. Use of the software is permitted only under the terms specified in the [LICENSE](LICENSE) file.

Copying, modifying, redistributing, sublicensing, or commercially exploiting this software without prior written permission is strictly prohibited.

For licensing inquiries or commercial permissions, please contact the copyright holder.
