# Reference Matching Tool

Repository for a bibliographic reference matching tool designed to match references from Crossref JSON files against [OpenCitations Meta](https://opencitations.net/meta). It implements a heuristic-based approach, enabling the retrieval and validation of bibliographic metadata even in cases of incomplete or inconsistent citation records and generates comprehensive reports with detailed statistics.

## Table of Contents

- [Features](#features)
- [Architecture Overview](#architecture-overview)
- [Installation](#installation)
- [Configuration](#configuration)
- [Usage](#usage)
- [Experiments of the paper](#experiments-of-the-paper)
- [Scoring System](#scoring-system)
- [Output Files](#output-files)
- [Logging System](#logging-system)
- [Error Handling](#error-handling)
- [Troubleshooting](#troubleshooting)
- [Performance Tips](#performance-tips)

---

## Features

- **Multi-Format Support**: Processes Crossref JSON and TEI XML files
- **Async Architecture**: Concurrent processing with asyncio and aiohttp for high performance
- **Intelligent SPARQL Matching**: 6 query strategies with early stopping when threshold is met
- **Sophisticated Scoring System**: Weighted scoring (max 48 points) based on DOI, title, authors, year, volume, and pages
- **GROBID Integration**: Enriches references using GROBID for unstructured text parsing
- **Bulk DOI Mode** (`--bulk`): Answers the ingestion question for DOI-bearing references thousands per request instead of one at a time, with optional author corroboration
- **Batch Matching of a Whole Dump** (`script/batch/`): The tool's rules as DuckDB joins over Meta's tables exported to Parquet, ~14× faster with the same matches, then a merge of all signals with reliability levels
- **Comprehensive Logging**: Multi-file logging system with 5 specialized logs
- **Rate Limiting**: Token bucket algorithm (2.5 req/s, burst of 10)
- **Concurrent Processing**: Semaphore-controlled parallelism (10 concurrent references)
- **Dynamic Threshold**: Automatic threshold adjustment (90% trigger)
- **Detailed Statistics**: Match rates, field contributions, query type distribution

---

## Architecture Overview

```text
Crossref JSON / TEI XML
     │  each reference: first author, titles (article, volume, journal), year, volume,
     │  first page, DOI, free text; the DOI cleaned and repaired, text in Unicode NFC
     ▼
Pass 1   queries to OpenCitations Meta, in this order, each only if the reference has its fields:
         year_and_doi, doi_title (unless --no-doi), author_title, year_author_page,
         year_volume_page, year_author_volume
         every candidate is scored, 0-48 points (see Scoring System)
           ├─ a candidate reaches the threshold (26): match, the search stops
           └─ otherwise the best candidate is a match from 0.9 × threshold (23.4 points)
     │ no match
     ▼
Pass 2   (--use-grobid, reference with free text) GROBID parses the free text: its year, first
         author, volume and DOI fill the empty fields and its title replaces the reference's;
         the queries run again, with the same acceptance
     │ no match
     ▼
Pass 3   (reference with a year) the queries that do not need the year run again without it;
         a match from 0.9 × threshold
     │ no match
     ▼
Unmatched, with the best score found (see Output Files)
```

---

## Installation

### Requirements

- Python 3.9+
- [uv](https://docs.astral.sh/uv/) (project & dependency manager)
- GROBID (optional, for processing fallback)
- Internet connection (for OpenCitations SPARQL endpoint)

### Setup — the virtual environment with `uv`

The project uses **[uv](https://docs.astral.sh/uv/)** to manage a local virtual
environment and its dependencies, declared in `pyproject.toml` and pinned in
`uv.lock`. You do **not** create or activate a `venv` by hand, and you do **not**
run `pip install` — `uv` does it for you.

From the repository root, create/sync the environment:

```bash
uv sync
```

This creates a `.venv/` directory (git-ignored) and installs the exact locked
dependencies (aiohttp, rapidfuzz, Unidecode, tqdm, requests, python-dotenv,
SPARQLWrapper). Re-run `uv sync` whenever `pyproject.toml`/`uv.lock` change.

Then run anything through **`uv run`** — it automatically uses `.venv` without
you activating it or setting `PYTHONPATH`:

```bash
# the matcher
uv run script/ReferenceMatchingTool.py <input> [options]

# the evaluation script
uv run script/evaluation.py <action> <input> [options]

# an arbitrary Python command inside the project env
uv run python -c "import aiohttp, rapidfuzz; print('env OK')"
```

> Note: fuzzy title matching uses **rapidfuzz** (the maintained successor to
> fuzzywuzzy); `uv sync` installs it, so there is nothing extra to set up.

If you prefer a classic activated shell you *can* do it, but it is optional:

```bash
# Windows (PowerShell)
.venv\Scripts\Activate.ps1
# macOS / Linux
source .venv/bin/activate
python script/ReferenceMatchingTool.py <input> [options]
```

Running the unit tests (uses a throwaway pytest, no change to the locked env):

```bash
uv run --with pytest pytest script/tests/
```

## Configuration

Operational settings can be provided through an external `.env` file, so you don't have to retype CLI flags on every run. Copy the template and edit it:

```bash
cp script/.env.example script/.env
```

The `.env` is loaded automatically when it sits in the directory you run the tool from (or a parent), or next to `ReferenceMatchingTool.py`. You can also point to one explicitly with `--env-file /path/to/.env`.

**Precedence** (strongest to weakest): explicit CLI flag → real environment variable → `.env` file → built-in default.

| `.env` variable | CLI flag |
|---|---|
| `SPARQL_ENDPOINT` | `--endpoint` |
| `MAX_CONCURRENT_REFERENCES` | `--max-concurrent-references` |
| `BURST_SIZE` | `--burst-size` |
| `RATE_LIMIT` | `--rate-limit` |
| `TIMEOUT` | `--timeout` |
| `MAX_RETRIES` | `--max-retries` |
| `THRESHOLD` | `--threshold` |
| `BATCH_SIZE` | `--batch-size` |
| `PAUSE_DURATION` | `--pause-duration` |
| `VALIDATE_OUTPUT` | `--validate-output` |
| `QUERY_CACHE_SIZE` | `--query-cache-size` |
| `ERROR_THRESHOLD` | `--error-threshold` |
| `LOG_LEVEL` | `--log-level` |
| `USE_GROBID` | `--use-grobid` |
| `GROBID_CONFIG_PATH` | `--grobid-config` |
| `USE_DOI` | `--use-doi` / `--no-doi` |

Defaults and meaning of each option are in [Command-Line Arguments](#command-line-arguments).

## Usage

### Basic Usage

#### Process Crossref JSON File
```bash
uv run script/ReferenceMatchingTool.py crossref_references.json \
    --output output_file.csv \
    --threshold 26 \
    --use-grobid \
    --grobid-config grobid_config.json
```
#### Process TEI XML File

```bash
uv run script/ReferenceMatchingTool.py references.tei.xml \
    --output output_file.csv \
    --threshold 26 \
    --use-grobid \
    --grobid-config grobid_config.json
```
#### Process Directory (Batch Mode)
```bash
uv run script/ReferenceMatchingTool.py input_directory/ \
    --batch \
    --output output_directory/ \
    --threshold 26 \
    --use-grobid
```
#### Disable the DOI-based queries
```bash
uv run script/ReferenceMatchingTool.py crossref_references.json \
    --output matches.csv \
    --no-doi
```
#### Adjust Rate Limiting and Burst Size
```bash
uv run script/ReferenceMatchingTool.py crossref_references.json \
    --output matches.csv \
    --rate-limit 1.5 \
    --burst-size 5
```

### Command-Line Arguments

| Argument | Type | Description | Default |
|----------|------|-------------|---------|
| `input` | str | **Required.** Path to input Crossref JSON or TEI XML file, or directory for batch processing | - |
| `--output, -o` | str | Output CSV file path (single mode) or directory (batch mode). Auto-generated if not specified | Auto-generated |
| `--threshold, -t` | int | Matching threshold (0-48): a candidate reaching it is a match; if none does, the best candidate is a match from 0.9 × threshold (see `--no-threshold-adjustment`). Lower = more matches, lower precision | 26 |
| `--use-grobid` | flag | Enable GROBID fallback to extract metadata from unstructured citation text when initial matching fails | False |
| `--grobid-config` | str | Path to GROBID configuration JSON file. If not specified, searches: current directory (`grobid_config.json`), `~/.grobid/config.json`, script directory, parent directories (up to 3 levels), and `GROBID_CONFIG_PATH` environment variable | None (auto-search) |
| `--batch, -b` | flag | Enable batch mode to process all JSON/XML files in the input directory concurrently | False |
| `--use-doi` / `--no-doi` | flag | Run or skip the DOI-based queries (year_and_doi, doi_title); skip them when the DOIs are unreliable | `--use-doi` |
| `--timeout` | int | Maximum time in seconds to wait for each SPARQL query response before timing out | 600 |
| `--max-retries` | int | Attempts per SPARQL query, the first included (see [Error Handling](#error-handling)) | 3 |
| `--batch-size` | int | Number of files processed simultaneously per batch. All files share **one** rate limiter, so `--rate-limit` is the real request rate of the whole run regardless of the batch size | 3 |
| `--pause-duration` | int | Delay in seconds between processing batches. With `--batch-size 1` it is applied after **every** file/work (10 s × 84k works ≈ 10 days of idle time), so it defaults to 0; the rate limiter already protects the server | 0 |
| `--query-cache-size` | int | Maximum number of SPARQL results kept in memory and reused when the exact same query is issued again — which happens systematically in the GROBID and "without year" passes, and whenever the same work is cited again. Reusing an identical query's result cannot change any score; it only saves requests. The run ends by printing how many queries were sent and how many were served from the cache. `0` disables it | 50000 |
| `--validate-output` | flag | After each file, check that its output CSV/stats are not near-empty and re-process it once if they are. Off by default because files with 0 references or 0 matches also produce a near-empty CSV and would be processed twice; turn it on if you suspect truncated outputs | False |
| `--error-threshold` | int | Batch mode: after this many files failing with an error the run pauses for 5 minutes, then the count restarts | 10 |
| `--log-level` | str | Console verbosity: DEBUG, INFO, WARNING or ERROR (the log files always get everything, see [Logging System](#logging-system)) | INFO |
| `--rate-limit` | float | Maximum SPARQL queries per second for the whole run (one limiter shared by every file) to respect the OpenCitations limit of 180 requests/minute | 2.5 |
| `--burst-size` | int | Maximum number of concurrent requests allowed in token bucket before rate limiting kicks in | 10 |
| `--no-threshold-adjustment` | flag | Enforce the raw `--threshold` instead of the adaptive lowering to 90% when a score is close | (adjustment on) |
| `--no-title-partial-ratio` | flag | Title similarity without `partial_ratio` (see [Scoring System](#scoring-system)), so that a very short Meta title ("Re", "Preface") does not score against every long title containing it. Changes results: on the paper's first random sample it removes the three wrong matches at the default threshold, with no correct match lost | False |
| `--grobid-page` | flag | The starting page extracted by GROBID fills an empty Crossref page (changes results: a few more matches on a dump sample) | False |
| `--skip-initial-surnames` | flag | No author queries when the surname is just an initial ("A.", "C.S."): they cost time and found nothing on a sample of the dump | False |
| `--endpoint` | str | OpenCitations Meta SPARQL endpoint (e.g. a local QLever) | `https://sparql.opencitations.net/meta` |
| `--max-concurrent-references` | int | Number of references processed in parallel | 10 |
| `--author-view`, `--author-title-view`, `--volume-view`, `--volume-page-view`, `--author-page-view` | str | Local QLever only: materialized views used by the corresponding queries instead of the full graph patterns; same results, faster | none |
| `--surname-block-min` | int | `author_title` from a local copy of the surname's block of the author-title view for surnames with at least this many rows (e.g. 100000); same results, much faster on common surnames. Needs `--author-title-view` | 0 (off) |
| `--env-file` | str | `.env` file to load (see [Configuration](#configuration)) | auto-discovered |
| `--force-restart` | flag | Batch mode: ignore any existing checkpoint in the output directory and reprocess every file from scratch | False |
| `--dump` | flag | Treat the input as a Crossref **dump** (`{"items":[...]}` JSON file, or a `.tar.gz` of such files) — each work is expanded to the matcher's input format and batch‑processed. Works with no references (no `reference-count` or no `reference` list — nothing to match) are not sent to the matcher: they are listed once in `works_without_references.tsv` (work, DOI, reference-count) and checkpointed as usual | False |
| `--limit` | int | With `--dump`, process only the first N works (0 = all). Handy for a quick test on a huge dump | 0 |

> **Checkpointing (batch mode):** progress is saved to `processing_checkpoint.pkl`
> **inside the `--output` directory**, so runs with different `-o` folders track
> their progress independently and can be resumed just by re-running the same
> command. Use `--force-restart` to redo a folder from scratch.

### Processing a Crossref dump (`--dump`)

The public Crossref data dump stores **many** works per file as
`{"items": [ {work}, ... ]}`, which is a different shape from the single‑work
API response (`{"message": {work}}`) the matcher reads. `--dump` bridges this: it
**streams** the dump one file at a time, wraps each work as `{"message": work}`
in memory, and matches it through the normal pipeline (one output CSV per work).
Because it streams — rather than expanding the whole dump to disk first — peak
disk/RAM stays bounded even for a multi‑terabyte dump. It accepts either a single
dump `.json` file or a `.tar.gz` archive of dump files, and is resumable (the
per‑output‑dir checkpoint skips works already done, so a re‑run continues where it
stopped).

```bash
# quick test on just the first work of a dump file
uv run script/ReferenceMatchingTool.py 0.json --dump --limit 1 -o out_dir --use-grobid

# a whole .tar.gz dump (all works)
uv run script/ReferenceMatchingTool.py crossref-data-2026-06.tar.gz --dump -o out_dir --use-grobid
```

### Bulk DOI mode (`--bulk`)

The matcher asks one question per reference. `--bulk` asks one question for
**two thousand DOIs at a time**, and answers only the ingestion question — *is
this reference already on OpenCitations Meta?* — for the references that carry a
DOI. It lives in a separate module (`script/bulk_doi.py`), imported by the main
tool, so the two logics stay apart: bulk never scores, never calls GROBID and
never touches the matcher's code path.

Measured on the same 1,520,805 references: the matcher took 20.9 days and
millions of requests, bulk took 24 minutes and 425 requests.

**Three phases**

| Phase | What it does | Where |
|---|---|---|
| 1 | Streams the dump one member at a time (constant RAM) and splits references into *with DOI* / *without DOI* | local |
| 1.5 | Deduplicates the DOIs on disk (`sort -u`, in‑memory fallback) — the same work cited a thousand times becomes one DOI to check | local |
| 2 | Checks the unique DOIs against Meta with `VALUES` queries, rate‑limited and checkpointed (resumable) | network |

```bash
# whole dump, existence check only
uv run script/ReferenceMatchingTool.py crossref-data-2026-06.tar.gz --bulk -o out_dir

# also corroborate with the author surname
uv run script/ReferenceMatchingTool.py crossref-data-2026-06.tar.gz --bulk --bulk-authors -o out_dir

# stand-alone, without the main tool
uv run script/bulk_doi.py crossref-data-2026-06.tar.gz -o out_dir --authors
```

| Flag | Default | Meaning |
|---|---|---|
| `--bulk` | off | Enable bulk mode (implies a dump input) |
| `--bulk-chunk-size` | 2000 | DOIs per SPARQL request |
| `--bulk-max-per-min` | 170 | Request ceiling per minute (the endpoint allows 180) |
| `--bulk-authors` | off | Also fetch author surnames and corroborate (see below) |
| `--bulk-same-as DIR` | — | Process only the works the matcher already completed in `DIR`, and write `references_index.csv`, so the two methods can be compared with `compare_bulk_matcher.py` |

**Output files**

| File | Contents |
|---|---|
| `matched_dois.txt` | DOIs already on Meta — nothing left to do |
| `unmatched_dois.txt` | DOIs not on Meta: **candidates** for ingestion, to be validated |
| `no_doi_references.jsonl` | The references without a DOI, for the matcher |
| `bulk_report.txt` / `bulk_summary.json` | Counts and per‑phase timings |
| `check_errors.txt` | DOIs whose chunk failed twice (retries, then a second pass at the end of the run); never counted as absent |

#### Author corroboration (`--bulk-authors`)

A DOI found on Meta proves the *identifier* is there; it does not prove the
reference meant that work (the DOI printed in the reference can be wrong).
`--bulk-authors` adds the check in the **same** pass: for each chunk, a second
query fetches the author surnames of the DOIs found present, and they are
compared locally against the surname in the reference. Existence never depends
on that second query (a plain join; the same pattern inside an `OPTIONAL` is
~150× slower on QLever).

The comparison strips accents, punctuation and one‑letter initials, matches on
word sets (so `LA Follegatti-Romero` ≡ `follegatti romero`, `Bos Van den` ≡ `van
den bos`), ignores spacing (`Vanduyne` ≡ `van duyne`) and allows a tight
similarity on words of 5+ letters for typos (`Stenflos` ≡ `Stenflo`).

Measured on 3,477 real DOIs: **97.9%** of the applicable cases corroborate.
Costs roughly 3× the time and 7× the bandwidth of the plain existence check.

Two extra output files, and one rule that matters:

| File | Contents |
|---|---|
| `corroborated_dois.txt` | DOI on Meta **and** surname agrees — the safest bucket |
| `discordant_authors.tsv` | `doi <TAB> surname in the reference <TAB> surnames on Meta` |

> A discordant surname **never demotes a DOI**. The work is on Meta either way;
> the row is flagged for inspection, not turned into a candidate. The inference
> only runs one way: agreement strengthens a *present*, disagreement never
> produces an *absent*.

The report also separates the two non‑corroborable cases — the work has no
authors recorded on Meta, and the reference has no author to compare — because
they mean different things.

### Batch matching of a whole dump (`script/batch/`)

The tool sends a few SPARQL queries per reference, which is right for a
continuous flow of new references but too slow for a backlog: the June 2026
Crossref dump has 779,472,572 references without a DOI, 466.8 million distinct.
At the tool's best measured speed (0.166 s a reference, local QLever) that is
years. `script/batch/` applies **the same rules** in bulk: Meta's tables are
exported once to Parquet, every query of the tool becomes a join in
[DuckDB](https://duckdb.org/) over a batch of ~200,000 references, and the
candidates are scored with the tool's own `calculate_matching_score` and chosen
as in the tool's loop (query order, stop at 26, threshold adjustment to 23.4).

| | Seconds a reference | June 2026 dump |
|---|---|---|
| Tool, local QLever (20,000 dump references) | 0.166 | years |
| Batch matching, GROBID in blocks of 100 (200,000 references) | 0.0118 | ~10 weeks |

**Same results as the tool.** On the paper's dataset (`evaluation.py metrics`)
the metrics and Tables 4-7 are identical, with and without DOI queries. On
20,000 dump references, of the tool's 1,397 matches 1,395 are identical, one is
found through another query and one is lost: the index of title words misses a
key inside a word ("Thermo Solutal" against "Thermosolutal" on Meta). Other
known differences, none of which changed a match in those tests: no "without year"
pass (it would only redo `author_title`, which does not filter on the year), page
ranges compared part by part, and the best row taken for each candidate work.

Use the tool for new references as they arrive, and the batch scripts for a
backlog such as a whole dump.

**Pipeline**

```
Crossref dump ── bulk_doi.py --authors ──> matched_dois.txt, unmatched_dois.txt, discordant_authors.tsv,
     │                                     check_errors.txt, corroborated_dois.txt, no_doi_references.jsonl
     │
     ├─ no DOI:   no_doi_references.jsonl ── prepare_dump.py ──> batches ── match_bulk.py --batches ──> main run CSVs
     ├─ DOI to verify: extract_dois_to_verify.py ──> dois_to_verify.jsonl ── prepare_dump.py ──> batches
     │                 ── match_bulk.py --batches --drop-grobid-doi ──> DOI run CSVs
     ├─ (optional) recheck_absent_dois.py ──> repaired DOIs, checked again on Meta
     └─ extract_doi_occurrences.py ──> doi_occurrences.parquet (who cites each verified DOI)
                         all of the above ── merge_citations.py ──> merge_*.parquet, to_check.csv
     (optional) a first merge ── judge_repaired_dois.py ──> repaired_judgement.parquet ── merge_citations.py --judgement
```

The batch scripts need DuckDB and PyArrow on top of the project's
dependencies: run them with `uv run --with duckdb --with pyarrow`.

**1. Export Meta's tables** from a QLever endpoint holding OpenCitations Meta
(authors, titles, dates, volumes, pages, DOIs; same patterns as the tool's
queries):

```bash
QLEVER=http://localhost:7011 QLEVER_TOKEN=<access token> OUT=meta_tables \
    bash script/batch/export_meta_tables.sh all
```

**2. Bulk DOI check** of the dump with author corroboration
([Bulk DOI mode](#bulk-doi-mode---bulk)): it also writes the references without
a DOI (`no_doi_references.jsonl`).

**3. Deduplicate and split into batches.** Two references are the same if the
matcher sees them as the same (same fields after the tool's normalization, free
text included), so each distinct reference is matched once and its outcome holds
for all its occurrences. The batch of a reference comes from its hash, so every
batch is a random sample.

```bash
uv run --with duckdb --with pyarrow python script/batch/prepare_dump.py \
    bulk_out/no_doi_references.jsonl batches --batches 2300
```

**4. Match the batches.** Each batch writes `batch_KKKK_matches.csv` and
`batch_KKKK_matches_unmatched.csv` (the tool's columns, plus `citing_work` and
`citing_work_doi`; one row per occurrence). A batch with both CSVs is done, so
re-running the same command resumes after an interruption.

```bash
uv run --with duckdb --with pyarrow python script/batch/match_bulk.py batches results \
    --batches --tables meta_tables --grobid-config data/grobid/config.json --grobid-batch 100 \
    --min-candidate-score 21.6 --memory 60GB --threads 16 --processes 16
```

| Option | Default | Meaning |
|---|---|---|
| `--batches` | off | The input is the folder of `prepare_dump.py` (without it: a folder of Crossref JSON files, like the tool's batch mode) |
| `--tables` | required | Folder of Meta's tables |
| `--grobid-config` | none | GROBID on the unmatched references with free text (pass 2), as in the tool; without it, pass 1 only |
| `--grobid-batch` | 0 | Citations per GROBID request (`processCitationList`); 0 = one request a citation, like the tool. 100 cut GROBID's time on 200,000 references from 2,319 to 540 s with the same matches |
| `--grobid-threads` | 8 | Parallel GROBID requests |
| `--min-candidate-score` | 23.4 | The best candidate under the threshold is written to the unmatched CSV with its score; 21.6 makes it possible to apply threshold 24 later, 16.2 any threshold from 18 up (0.9 x the threshold). The accepted matches do not change |
| `--best-candidate` | off | No early stop at the first candidate reaching 26: the candidate with the most points over all the queries wins. On the held-out set it gives exactly the paper's held-out table (at 26: 17 wrong of 1,498 instead of 27; the early stop sometimes picks a Meta duplicate of the right work); no measurable time cost. With `--min-candidate-score 16.2`, one run gives the exact results of every threshold from 18 up |
| `--drop-grobid-doi` | off | Drop a DOI that GROBID finds in the text of a reference given without one: only for the discordant references of the DOI run, whose DOI was removed on purpose |
| `--memory` | 20GB | DuckDB's memory limit. If a pass runs out of memory it is split in half and redone (same outcome: references are independent) |
| `--threads` / `--processes` | 8 / 8 | DuckDB threads / processes computing the scores |
| `--temp` | system temp | DuckDB's temporary files. **Two DuckDB jobs running at the same time need two folders** (a shared one corrupts the files) |
| `--temp-max` | 100GB | Maximum space of DuckDB's temporary files |
| `--threshold` | 26 | Acceptance threshold: a match from 0.9 × threshold points; without `--best-candidate` the early stop is at the first candidate reaching it, so each threshold needs its own run. The default `--min-candidate-score` becomes 0.9 × threshold |
| `--top-candidates N` | 0 (off) | With `--best-candidate`: also write `<file>_candidates.csv` with the N best candidate works of each pass and their scores (used to measure a fallback to the next candidate when the best one is rejected). The matches do not change |
| `--no-title-partial-ratio` | off | As the tool's option: title similarity without `partial_ratio` (changes results) |
| `--batch-size` / `--chunk` | 20,000 / 2,000 | JSON input only: references per batch; references per chunk of the scores handed to the processes |

Two settings of the run on the dump are always on in `match_bulk.py`, while in the tool they are options
(`--grobid-page`, `--skip-initial-surnames`): the starting page extracted by GROBID fills an empty one, and no
author query is run when the surname is a bare initial. On 2,000 references of the dump they add one match.

On the June 2026 dump, a batch of ~200,000 distinct references (~310,000
occurrences) takes ~2,400 s with 16 threads and 16 processes.

**5. Verify the references with a DOI** that the bulk check could not settle:
absent (the DOI is not on Meta), discordant (the DOI is on Meta but the surname
differs: the DOI is removed, so the matcher judges on the other fields only) and
error (the check failed). They go through the same batch matching, in their own
folders:

```bash
uv run python script/batch/extract_dois_to_verify.py crossref-data-2026-06.tar.gz bulk_out dois_to_verify.jsonl
uv run --with duckdb --with pyarrow python script/batch/prepare_dump.py dois_to_verify.jsonl doi_batches --batches 80
uv run --with duckdb --with pyarrow python script/batch/match_bulk.py doi_batches doi_results \
    --batches --drop-grobid-doi --tables meta_tables --grobid-config data/grobid/config.json --grobid-batch 100 \
    --min-candidate-score 21.6
```

If the bulk check ran with a `normalize_doi` older than the current one (before
20/10/2026: no repair of Unicode dashes, `%2f`, trailing punctuation, spaces) or
had failed chunks, `recheck_absent_dois.py bulk_out recheck` checks the repaired
DOIs and the errors again on Meta, with the authors.

**6. Occurrences of the verified DOIs.** The bulk check keeps only unique DOIs;
the merge needs who cites them, so the dump is read once more (12 hours for the
2.05 billion occurrences of the June 2026 dump). Use `--legacy-normalization` for
a bulk run made before 20/10/2026.

```bash
uv run --with pyarrow python script/batch/extract_doi_occurrences.py crossref-data-2026-06.tar.gz doi_occurrences.parquet
```

**7. Merge** everything into one row per occurrence, with the cited work and a
reliability level:

```bash
uv run --with duckdb --with pyarrow python script/batch/merge_citations.py \
    dois_to_verify.jsonl doi_results merged --recheck recheck --no-doi results \
    --verified doi_occurrences.parquet --bulk bulk_out --memory 30GB
```

| Level | When |
|---|---|
| `high` | Two independent signals agree: the DOI and the matcher find the same work, or the DOI exists and the surname agrees |
| `medium` | One signal: the DOI exists (also with a disagreeing surname, if the matcher does not contradict it), or only the matcher |
| `to check` | The DOI leads to one work and the matcher to another: the DOI wins, the matcher's work stays in `matcher_doi` / `matcher_omid`; the rows are also written to `to_check.csv` |
| `none` | No link: these go to the triage for ingestion into Meta, printed at the end by best candidate (none; under 21.6, uncertain; from 21.6 up, probable duplicate) |

The output columns are `citing_work`, `citing_work_doi`, `ref_id`,
`category` (`verified`, `absent`, `discordant`, `error` or `no DOI`),
`original_doi`, `repaired_doi`, `cited_doi`, `cited_omid`, `level`, `source`,
`score`, `matcher_doi`, `matcher_omid`, `matcher_query` (the strategy that found
the candidate) and `authors` (the bulk's surname check: `agrees`, `disagrees` or
empty); `source` says which signals made the link (for example
`repaired DOI + surname`). The matcher's threshold is not fixed in the matching:
`--threshold T` counts as a match every candidate from 0.9 × T points up, and it
is exact only if `match_bulk.py` ran with `--min-candidate-score` 0.9 × T or
lower. `--corrections` applies human judgements last, one row per occurrence
(`citing_work`, `ref_id`, `verdict` = `right`, `wrong` or `other work`,
`cited_doi`, `cited_omid`, plus any notes): `right` makes the row `high`,
`wrong` removes the link, `other work` replaces the cited work, and `source`
gets "(confirmed / rejected / corrected by hand)"; the evidence columns are kept,
so the corrections survive every rerun of the merge. Each part is written to its own file (`merge_with_doi.parquet`,
`merge_no_doi.parquet`, `merge_verified.parquet`) to stay within memory on
billions of rows (2.08 billion rows took 16 minutes with 4 threads).

**8. (Optional) Judge the repaired DOIs citation by citation.** The bulk check
judges the surname once per DOI: one citation with the right surname makes all
the citations of that DOI agree, also those that have only the DOI. On the June
2026 dump, 396,348 citations with a repaired DOI were `high` this way without
any data of their own. `judge_repaired_dois.py` compares the data written in
each reference (surname, title, year, volume, page) with the Meta work of its
repaired DOI, with the tool's points and without the DOI's 15 (6.03 million
citations in 3 minutes), and the merge uses it with `--judgement`:

```bash
uv run --with duckdb --with pyarrow python script/batch/judge_repaired_dois.py \
    merged dois_to_verify.jsonl meta_tables repaired_judgement.parquet
uv run --with duckdb --with pyarrow python script/batch/merge_citations.py \
    dois_to_verify.jsonl doi_results merged --recheck recheck --judgement repaired_judgement.parquet
```

| Points of the reference's own data | Level | Source |
|---|---|---|
| 10 or more | `high` | `repaired DOI + reference data` |
| 1 to 9 | `medium` | `repaired DOI, weak data` |
| 0, with data | `to check` | `repaired DOI, data disagree` |
| no data, the matcher's best candidate under the threshold is the DOI's work with 10 points or more | `high` | `repaired DOI + matcher candidate` |
| no data, the candidate is another work with 18 points or more | `to check` | `repaired DOI, different matcher candidate` |
| no data, otherwise | `medium` | `repaired DOI, existence only` |

The matcher's own decision (same work: `high`; another work: `to check`) comes
first. On the paper's gold standard, pairing each reference with its DOI and with
the DOI of another reference of the same bibliography: 10 points or more for
61.4% of the right DOIs and 1.3% of the wrong ones; 0 points with data for none of
the right DOIs and 50.6% of the wrong ones; the surname alone agrees with 11.6% of
the wrong DOIs. The 10 and 18 points of the matcher's candidate are a choice, not
measured. The output gets the columns `ref_points` and `ref_fields` (the fields
that agree). On the June 2026 dump the part with a DOI went from 5,093,151 `high`
to 4,724,025 and from 173,381 `to check` to 178,062.

---

## Experiments of the paper

The folder [`experiments/`](experiments/README.md) holds the scripts and data behind the evaluation of the
paper (revised version): the runs and scripts behind every table (Tables 3-9), the held-out experiment with its
wrong matches divided by type, the two random samples of 2,000 references from the dump with the manual check
of every match down to threshold 18, the check against the OpenCitations Index, the references that no matcher
can link, the comparison of early stop and best candidate, the runs at every threshold with and without
`partial_ratio`, and the five filtering rules against wrong matches below 24 points: `rules.py` (frozen before
the second sample was drawn, and tested on it) and `apply_rules.py`, which applies them as a filter to the
output of any run while their integration into the pipeline is under development. Its README says which script
produces which table, under which conditions (commit of the tool, Meta 9.3.0 on a local QLever, GROBID 0.9.1),
and how to regenerate each result.

---

## Scoring System

Each candidate returned by a query is compared with the reference field by field:

| Field | Points | When |
|---|---|---|
| DOI | 15 | Same DOI |
| Title | 14, 13, 12, 11 or 10 | Similarity 100, above 90, above 85, above 80, above 75; 0 at 75 or less |
| First author | 7 | Same surname, tolerant to accents, particles, word order and small typos (the queries also look up the capitalised and accent-free forms) |
| Year | 1 | Same year; an adjacent year gives 0 |
| Volume | 3 | Same volume |
| First page | 8 | Same starting page, leading zeros ignored |
| **Total** | **48** | 33 without a DOI |

The candidate's title is compared with the reference's article title, volume title and journal title, all
normalized (accents, case, punctuation), and the best of the three counts. The similarity is the highest of four
`rapidfuzz` measures: `ratio`, `partial_ratio` (the shorter title found inside the longer one; left out with
`--no-title-partial-ratio`), `token_sort_ratio` and `token_set_ratio`.

A candidate reaching the threshold (26 points, `--threshold`) is a match. If none does, the best candidate is a
match from 0.9 × 26 = 23.4 points (`--no-threshold-adjustment` turns this off). Several queries already filter on
the author, the volume or the DOI, so those points partly reflect which query found the candidate.

### Examples

#### Example 1: Perfect Match (48/48 points)

```
Reference Input:
  Title: "Deep Learning in Medical Imaging"
  DOI: 10.1234/example.2020.001
  Authors: ["Smith, J.", "Johnson, M."]
  Year: 2020
  Volume: 15
  Pages: 123-145

OpenCitations Candidate:
  Title: "Deep Learning in Medical Imaging"
  DOI: 10.1234/example.2020.001
  Authors: ["Smith, John", "Johnson, Mary"]
  Year: 2020
  Volume: 15
  Start Page: 123
  End Page: 145

Score Calculation:
  ✓ DOI exact match:        +15 points
  ✓ Title 100% match:       +14 points
  ✓ Author match (Smith):   +7 points
  ✓ Year exact:             +1 point
  ✓ Volume match:           +3 points
  ✓ Page match (123):       +8 points
  ─────────────────────────────────
  TOTAL:                    48 points ✓ MATCH
```

#### Example 2: Match without a DOI (30/48 points)

```
Reference Input:
  Title: "Machine learning methods in data analysis"
  First author: Doe
  Year: 2019
  Volume: 12
  First page: 45

OpenCitations Candidate:
  Title: "Machine Learning Techniques for Data Analysis"
  Authors: ["Doe, Alice", "Brown, Bob"]
  Year: 2019
  Volume: 12
  Start Page: 45

Score Calculation:
  ✗ No DOI in the reference:  +0 points
  ✓ Title similarity 84.5:    +11 points
  ✓ Author match (Doe):       +7 points
  ✓ Year exact:               +1 point
  ✓ Volume match:             +3 points
  ✓ Page match (45):          +8 points
  ─────────────────────────────────
  TOTAL:                      30 points ✓ MATCH
```

#### Example 3: Another work by the same author (11/48 points)

```
Reference Input:
  Title: "Quantum computing review"
  First author: Doe
  Year: 2021
  Volume: 12
  First page: 45

OpenCitations Candidate (found by year_author_volume):
  Title: "Error correction with superconducting qubits"
  Authors: ["Doe, Alice"]
  Year: 2021
  Volume: 12
  Start Page: 301

Score Calculation:
  ✗ No DOI in the reference:  +0 points
  ✗ Title similarity 46.2:    +0 points
  ✓ Author match (Doe):       +7 points
  ✓ Year exact:               +1 point
  ✓ Volume match:             +3 points
  ✗ Page (45 vs 301):         +0 points
  ─────────────────────────────────
  TOTAL:                      11 points ✗ NO MATCH
```

---

## Output Files

For each input file, with output `results.csv` (in batch mode one per file, in the output folder):

### 1. Matches: `results.csv`

```csv
reference_id,article_title,matched_title,score,matched_doi,meta_id,query_type
ref_26,N/A,Quantum Source Of Entropy For Black Holes,30,10.1103/physrevd.34.373,https://w3id.org/oc/meta/br/061703526483,author_title
```

`meta_id` is the matched work on OpenCitations Meta, `query_type` the query that found it.

### 2. Unmatched references: `results_unmatched.csv`

```csv
reference_id,year,volume,first_page,first_author_lastname,article_title,volume_title,journal_title,doi,unstructured,best_score,score_original,score_after_grobid,score_without_year,grobid_attempted,grobid_fields,grobid_scored,threshold_failed,queries_failed
ref_2,2019,12,45,Doe,"Deep Learning Review",,,10.9999/dlr.2019,,12,12,N/A,N/A,No,,No,Yes,0
```

| Column | Meaning |
|---|---|
| `best_score` | The best score of a candidate over the passes (`N/A`: no query found a candidate) |
| `score_original`, `score_after_grobid`, `score_without_year` | The best score of each pass. Filled for TEI input; for Crossref JSON `score_original` repeats `best_score` and the other two are `N/A` |
| `grobid_attempted`, `grobid_fields`, `grobid_scored` | For TEI input: whether GROBID was called, the fields it extracted, whether the pass after it found a candidate (for Crossref JSON: `No`, empty, `No`) |
| `threshold_failed` | `Yes`: a candidate was found but stayed below the threshold; `No`: no candidate |
| `queries_failed` | Queries lost to timeouts or errors (see [Error Handling](#error-handling)): if above 0, reprocess the reference |

### 3. Statistics: `results_stats.txt`

```txt
Processing Statistics
==================================================
Total references processed: 34
Total matches found: 22
Processing errors: 0
Match percentage: 64.71%

Coverage Breakdown:
──────────────────────────────────────────────────
References with DOI: 0
References with title: 34
References with author: 33
References with year: 31
References with volume: 26
References with page: 30

Field Match Statistics:
──────────────────────────────────────────────────
DOI matches: 0
Author exact matches: 19 (57.6%)
Year exact matches: 21
Year adjacent matches (±1): 1
Year total match rate: 71.0%
Title exact matches: 21
Title fuzzy matches: 1
Title total match rate: 64.7%
Volume matches: 20 (76.9%)
Page matches: 20 (66.7%)

Query Type Distribution:
──────────────────────────────────────────────────
  author_title: 19 (86.4%)
  year_volume_page: 3 (13.6%)

Timestamp: 2026-10-07T22:38:58.375389
```

With GROBID on, a last block gives the GROBID attempts, the matches found after GROBID and their share.

### 4. HTML report

In batch and dump mode, `processing_report.html` in the output folder, with the statistics of the whole run,
field contributions, query type distribution and charts.

---

## Logging System

The tool writes five log files in the folder it is run from:

| File | Content |
|---|---|
| `reference_matching_main.log` | Everything, from DEBUG up, including the three logs below |
| `reference_matching_errors.log` | Warnings and errors: lost queries, 429s, server errors, failed files |
| `reference_matching_queries.log` | The queries run for each reference and their results |
| `reference_matching_scores.log` | The score of each candidate, field by field, and the early stops |
| `reference_matching_authors.log` | The comparison of the first author's surname |

The queries, scores and authors logs are fed by their own loggers (`refmatch.queries`, `refmatch.scores`,
`refmatch.authors`). The console shows the messages from `--log-level` up. Each file rotates at 10 MB and keeps
5 backups, in UTF-8.

Sample lines of `reference_matching_main.log`:

```
2026-10-07 22:38:12 - DEBUG - [refmatch.queries:run_sparql_matching_loop:2320] - Query 1/4: author_title
2026-10-07 22:38:12 - DEBUG - [refmatch.queries:_execute_query:1391] - ✅ Query (author_title) returned 3 results
2026-10-07 22:38:12 - DEBUG - [refmatch.scores:calculate_matching_score:2075] - 📊 SCORE BREAKDOWN: Author exact match: +7; Year exact: +1; Title exact (100): +14; Volume match: +3; Page match: +8 → TOTAL 33
2026-10-07 22:38:12 - DEBUG - [refmatch.scores:run_sparql_matching_loop:2348] - 🎉 EARLY STOP: score 33 ≥ 26 (author_title, DOI=10.1016/j.example.2019.01.002)
```

---

## Error Handling

Each SPARQL query gets `--max-retries` attempts (3, the first included):

| Error | What the tool does |
|---|---|
| 429, rate limit | Pauses every request of the run for min(60, 2^n × 5) seconds and empties the token bucket, then retries |
| 429 with "timed out" (QLever's time limit) | No retry: the same query would time out again |
| 500, 502, 503, 504 | Retries after 2^n seconds plus up to 1 second of jitter |
| Timeout (`--timeout`) | Retries after 2 seconds, with the same timeout |
| Network error, unreadable response, other HTTP status | Retries after 2^n seconds |

A query that still fails with a timeout, a network error or an unreadable response is lost: the other queries of
the reference go on, and the unmatched CSV counts it in `queries_failed`, so that the reference can be reprocessed.
A query that still gets a 429 (rate limit) or a 5xx (server error) after all its attempts stops the whole reference:
the error goes to `reference_matching_errors.log`, but the unmatched CSV shows the reference with no candidate and
`queries_failed` at 0, so the CSV does not reveal it. GROBID errors are logged, and the reference goes on
without GROBID's fields. An input file is read as UTF-8, UTF-8 with BOM, cp1252 or Latin-1, in this order; if none
works, the file fails. In batch mode, after `--error-threshold` failed files (10) the run pauses for 5 minutes.

---

## Troubleshooting

#### Issue 1: Few matches

```
Symptom: low match rate
Possible causes:
  ✗ The cited work is not on OpenCitations Meta (most books and book chapters)
  ✗ Too few fields for any query: the queries need first author and title, or the year
    with two of first author, volume and first page, or the DOI with the year or the title
  ✗ The reference is only free text and GROBID is off
  ✗ Queries lost to timeouts or errors

Solutions:
  ✓ Enable GROBID (--use-grobid)
  ✓ Read the unmatched CSV: threshold_failed says whether a candidate was found below the
    threshold; queries_failed > 0 means lost queries (reprocess those references)
  ✓ A lower threshold gives more matches at lower precision (see Performance Tips)
```

On the references without a DOI of the Crossref dump, about 7% are matched at the default threshold.

#### Issue 2: Rate Limiting Errors

```
Symptom: frequent 429 warnings in reference_matching_errors.log
Possible causes:
  ✗ More requests than the endpoint allows (180 a minute on the public endpoint)

Solutions:
  ✓ Lower --rate-limit (default 2.5 a second) and --burst-size (default 10)
  ✓ Note: one limiter is shared by the whole run, so --batch-size does not change the request rate
```

#### Issue 3: GROBID Connection Failed

```
Symptom: "Failed to initialize Grobid" in the log; the run goes on without GROBID
Possible causes:
  ✗ GROBID server not running
  ✗ Wrong server URL in config
  ✗ Network/firewall issues

Solutions:
  ✓ Start GROBID server: docker run -d -p 8080:8070 grobid/grobid:0.9.1-full
  ✓ Check grobid_config.json URL
  ✓ Test connection: curl http://localhost:8080/api/isalive
```

#### Issue 4: Input File Not Read

```
Symptom: "Failed to read file with all encodings" in the log
Possible causes:
  ✗ The file is not valid JSON, or not in UTF-8, cp1252 or Latin-1

Solutions:
  ✓ Check that the file is a valid Crossref JSON (or TEI XML) file and save it as UTF-8
```

## Performance Tips

### Optimizing Match Rates

1. **Complete metadata**: the more fields a reference has, the more queries can run and the more points the right candidate gets
2. **Enable GROBID**: a reference given only as free text can be queried only after GROBID has extracted its fields
3. **Adjust the threshold**: a lower threshold gives more matches at lower precision. On two random samples of references without a DOI from the Crossref dump (Tables 8 and 9 of the paper), 6.9% are matched at 26 with 97.8% precision, 11.0% at 24 with 95.0%, 15.0% at 22 with 85.0%. Below 24 many of the added matches are wrong (book reviews, chapters of the cited book, other works by the same author), unless the filtering rules of [`experiments/`](experiments/README.md) are applied (93.5% at 22). These numbers come from the batch matcher choosing the best candidate; the tool's early stop gave the same precision at 26 and 24

### Optimizing Speed

1. **Local endpoint**: a local QLever holding Meta (`--endpoint`) has no public rate limit, so `--rate-limit` can be raised; its materialized views (`--author-view` and the others) and `--surname-block-min` give the same results faster
2. **Parallelism**: `--batch-size` (files at a time, default 3) and `--max-concurrent-references` (default 10); on the public endpoint more parallelism mostly brings more 429 errors, since the request rate stays `--rate-limit`
3. **Timeout**: a shorter `--timeout` ends slow queries sooner, but a query that times out is lost, with its candidates
4. **A whole dump**: use the [batch matching](#batch-matching-of-a-whole-dump-scriptbatch) of `script/batch/` (~14× faster, same matches)

---
