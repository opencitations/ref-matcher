# Experiments of the paper

This folder holds the scripts and data behind the evaluation in the paper *A pipeline for matching
bibliographic references with incomplete metadata: experiments with Crossref and OpenCitations*. It also
holds the checks added in the second review round, and table and section numbers below refer to the revised
version of the paper. Every table and number can be regenerated from the files in `results/`. The runs that produced those files need OpenCitations Meta and GROBID; the scripts that turn
them into tables do not.

## Conditions of the runs

| | |
|---|---|
| Tool | this repository, commit `6934a87` (7-8 October 2026), for Sections 4.1-4.4; `--no-title-partial-ratio` (default off) was added later |
| Batch matcher | `../script/batch/match_bulk.py`, for the random samples at every threshold (Sections 4.5-4.6, November-December 2026): the tool's queries and score as joins on tables exported on 13-14 October 2026 from the same QLever instance. Like the run on the dump, it always lets the starting page extracted by GROBID fill an empty one and runs no author query when the surname is a bare initial; on 2,000 references of the dump this adds one match |
| OpenCitations Meta | dump version 9.3.0 (30 September 2026, https://doi.org/10.5281/zenodo.23063958), loaded in a local QLever 0.6.0 instance instead of the public endpoint (no request rate limit) |
| GROBID | 0.9.1 (`grobid/grobid:0.9.1-full`), `data/grobid/config.json` |
| Crossref dataset | `data/crossref_dataset`: 100 publications of the Gold Standard, 4,480 references (see below) |
| Crossref dump | June 2026: 2,828,784,056 references, of which 779,472,572 without a structured DOI |

**Acceptance.** The threshold is 26 points out of 48 (33 without a DOI). A candidate is accepted from 90% of
the threshold (23.4), so in practice from 24 points (scores are integers):

| Nominal threshold | 26 | 24 | 22 | 20 | 18 | 16 |
|---|---|---|---|---|---|---|
| Lowest accepted score | 24 | 22 | 20 | 18 | 17 | 15 |

**One run for every threshold.** The references without a DOI and the held-out are run with threshold 1000:
the tool never accepts, goes through every pass (original metadata, GROBID, without the year) and returns the
best candidate of each pass. At threshold *t* a reference is accepted by the first pass whose best candidate
scores at least 0.9 × *t* (`common.accepted`).

**Best candidate and early stop.** Table 7 keeps the best candidate of each pass. The tool as it runs instead
stops at the first candidate reaching the threshold, in query order. Both accept the same references; they can
choose a different record of the same work. `paper_runs.py heldout_tool` measures the tool as it runs.
`script/batch/match_bulk.py --best-candidate` gives the batch matcher the best-candidate choice.

**Crossref dataset.** The Gold Standard (`data/GoldStandard_TEI`, 112 files) has 108 publications and 4 test
files (`z_notes_test*`). The dataset has the 100 publications whose DOI in the Gold Standard list was usable.
Of the other 8, 5 have no DOI in the list, 2 have a malformed DOI (`10.1589/jpts.31.785,` and
`10.1007/jhep10(2019`), and 1 (COM-SCI_25) was left out by mistake. Five of the 100 have no deposited
references. Three files are named `SCI_26-28` instead of `COM-SCI_26-28`.

## From scripts to the paper

| Paper | Script | Data (in `results/` unless stated) |
|---|---|---|
| Table 3, Gold Standard | `script/ReferenceMatchingTool.py`, then `script/evaluation.py metrics` | `table3_gold_standard/`; the ground truth is `data/results/doi_results/` |
| Table 4, Crossref dataset | as above, with and without `--no-doi` | `table4_with_doi_queries/`, `table4_without_doi_queries/`; the same ground truth |
| Section 4.2, precision per reference (99.80% and 98.90%) | `script/evaluation.py per_ref_metrics` | the same two folders |
| Table 5, failures; Table 6, type of cited work; the breakdown of the 255 rejected candidates (Section 4.3) | `paper_runs.py`, then `tables.py` | `dataset_results.jsonl` → `tables.txt` |
| Section 4.3, the 165 references queried only thanks to GROBID | `failures_grobid.py` | `dataset_results.jsonl` |
| Table 7, held-out | `paper_runs.py`, then `tables.py` | `heldout_results.jsonl` → `tables.txt` |
| Table 7b, wrong matches of the held-out by type, best candidate and early stop | `heldout_errors.py` | `heldout_errors.csv`, `heldout_tool26_results.jsonl`, `heldout_tool24_results.jsonl` |
| Section 3.1, the two random samples of 2,000 references (seeds 7 and 8) | `random_sample.py`, `second_sample.sh` | `random_sample/`, `random_sample_2/` (samples, citing works) |
| Section 4.5, rate and manual check of the 140 matches of the first sample (7.0%; 97.9%, strict 95.7%) | `manual_check.py` | `manual_check/` (`judgements.csv`, `side_by_side.txt`, `meta_records.json`) |
| Section 4.5, rate of the run on the whole dump (6.58% on 563 million references) | `thresholds.py dump-rate` | the output of the run on the dump (not in the repository) |
| Section 4.5, the scenario from the 914 references of our sample (96 to 173 million) | `tables.py` | `tables.txt` (block "TABLE 8 - 914 references", the Table 8 of the submitted version) |
| Section 4.5, links already in the OpenCitations Index (34 of 137, 24.8%) | `index_check.py` | `index_check_input.csv`, `index_check_140.csv` |
| Section 4.5, early stop against best candidate on the first sample | `early_stop.py` | `early_stop_first_sample/` |
| Section 4.5, every threshold with and without `partial_ratio` and with early stop | `run_thresholds.sh`, `thresholds.py` | `thresholds_report.txt` (run of 1 December 2026, GROBID 0.9.1) |
| Section 4.5, references without a DOI that no matcher can link (6.15%) | `unmatchable.py` | `unmatchable.txt` |
| Table 8, the two random samples at every threshold, and Table 9, the effect of the rules | `tables_8_9.py` | `rules_first_sample/`, `rules_second_sample/` (every match judged by hand), `index_check_140.csv` → `tables_8_9.txt` |
| Section 4.6, the five rules, frozen on 1 December 2026 (commit 43911f6) and tested on the second sample | `rules.py`, `second_sample.sh` | `rules_first_sample/` (where they were written), `rules_second_sample/` |
| Section 4.6, the rules applied as a filter to the output of any run (their integration into the pipeline is under development) | `apply_rules.py` (imports `rules.py`, which stays unchanged) | writes the kept matches and `rules_applied.csv` in the folder given |
| Section 4.6, the fallback to the next candidate (not adopted) | `fallback_runs.sh` (`match_bulk.py --top-candidates 5`), `fallback.py` | `fallback_first_sample/`, `fallback_second_sample/` |
| Manual check of the 219 matches the first sample adds from threshold 26 down to 18 | `manual_check.py` | `manual_check/below_26/` (same files) |

## How to regenerate

From this folder, with the tool's dependencies installed (`pip install -r ../script/requirements.txt`, or
`uv run` from the repository root). The commands below that need nothing else read only `results/`.

```bash
# Tables 3 and 4 (from the repository root): TP, FP, FN, TN, precision, recall, F1
python script/evaluation.py metrics - --check_doi_dir data/results/doi_results \
    --matches_dir experiments/results/table3_gold_standard --output_dir <out>          # 2,978 / 0 / 577 / 6
python script/evaluation.py metrics - --check_doi_dir data/results/doi_results \
    --matches_dir experiments/results/table4_with_doi_queries --output_dir <out>       # 2,514 / 0 / 1,041 / 6
python script/evaluation.py metrics - --check_doi_dir data/results/doi_results \
    --matches_dir experiments/results/table4_without_doi_queries --output_dir <out>    # 2,422 / 0 / 1,133 / 6
# precision per reference: the matched work compared with the reference's Crossref DOI, one reference at a time
python script/evaluation.py per_ref_metrics - --crossref_dir data/crossref_dataset \
    --matches_dir experiments/results/table4_without_doi_queries --output_dir <out>    # 27 of 2,452: 98.90%

# from this folder
python tables.py                          # Tables 5-7, the breakdown of Section 4.3 and the scenario from
                                          # the 914 references (Section 4.5) -> results/tables.txt
python tables_8_9.py                      # Tables 8 and 9 -> results/tables_8_9.txt
python failures_grobid.py                 # Section 4.3: 165 references queried only thanks to GROBID
python heldout_errors.py                  # Table 7b: wrong matches of the held-out, precision under three criteria
python manual_check.py summary            # the 140 matches: 137 correct, 97.9% [93.9-99.3]; with the 219 below 26,
                                          # best candidate: 138/141 at 26, 95.2% at 24, 85.4% at 22, 80.7% at 20, 79.2% at 18
python index_check.py summary             # 34 of the 137 correct matches already in the Index (24.8%)
```

`tables.py` queries Meta only for one row of Table 5 (cited DOIs absent from Meta; by default the public
endpoint, which on 30 November 2026 gave the paper's table). With `SKIP_META=1` it sends no query, and that
reference is counted among "no query can be formulated". `data/results/goldstandard_tool_nuovo/` is an
incomplete run (84 of the 112 files), not the run of Table 3.

The commands below need the services or the dump:

```bash
# the runs behind Tables 5-7 (OpenCitations Meta at ENDPOINT, GROBID 0.9.1)
ENDPOINT=<Meta SPARQL endpoint> python paper_runs.py dataset
ENDPOINT=<Meta SPARQL endpoint> python paper_runs.py heldout
ENDPOINT=<Meta SPARQL endpoint> THRESHOLD=26 python paper_runs.py heldout_tool
ENDPOINT=<Meta SPARQL endpoint> python paper_runs.py rerun heldout     # references whose queries failed

# Table 4 runs, and the tool on the random sample
python ../script/ReferenceMatchingTool.py ../data/crossref_dataset --batch --output <folder> --use-grobid --endpoint <Meta>
python ../script/ReferenceMatchingTool.py results/random_sample --batch --output <folder> --use-grobid --endpoint <Meta>

# the random sample (no_doi_references.jsonl is written by ../script/bulk_doi.py on the dump)
python random_sample.py draw <no_doi_references.jsonl> <folder> 2000
python random_sample.py citing <no_doi_references.jsonl> results/random_sample <citing_works.csv>

# manual check and Index (public APIs of OpenCitations)
python manual_check.py side-by-side
python index_check.py build && python index_check.py check

# the dump: references without content, rate of a dump run
python unmatchable.py <batches folder of ../script/batch/prepare_dump.py>
python thresholds.py dump-rate <output folder of match_bulk.py --batches>

# every threshold, with and without partial_ratio (batch matcher, Meta tables, GROBID 0.9.1)
OUT=<folder> TABLES=<Meta tables> bash run_thresholds.sh
# early stop against best candidate on the random sample, from the folder of run_thresholds.sh
python early_stop.py side-by-side <folder> results/early_stop_first_sample
python early_stop.py evaluate <folder> results/early_stop_first_sample      # after judging the new records
# the same precision at 26 and 24 (97.9%, 95.2%; one record differs); at 18, 74.4% with early stop, 79.2% best candidate
# the rules as a filter on a run (match_bulk.py --best-candidate --min-candidate-score 14.4 for thresholds below 26);
# on the two samples at 18 it keeps 287 and 249 matches, 268 and 233 correct, as rules.py evaluate
python apply_rules.py results/random_sample <run folder> <out folder> --threshold 18 --citing results/random_sample/citing_works.csv
# the rules with a fallback to the next candidate: the 5 best candidates of each reference on both samples
OUT=<folder> TABLES=<Meta tables> bash fallback_runs.sh
python fallback.py side-by-side results/random_sample <folder>/sample_1_top results/rules_first_sample results/fallback_first_sample
python fallback.py side-by-side results/random_sample_2 <folder>/sample_2_top results/rules_second_sample results/fallback_second_sample
python fallback.py evaluate ...      # same arguments, after judging the new records
# both samples at 18: rules 93.5% [91.1-95.3], rules + fallback 92.5% [90.0-94.4]; the fallback
# rescues 13 references of 4,000, 7 right and 6 wrong; at 24 it never fires

# the rules: on the first sample (reproduces the numbers they were written with), then the second sample
python rules.py evaluate results/random_sample results/rules_first_sample
SRC=<no_doi_references.jsonl> OUT=<folder> TABLES=<Meta tables> bash second_sample.sh
python rules.py side-by-side results/random_sample_2 <folder>/sample_2_best_candidate results/rules_second_sample
python rules.py evaluate results/random_sample_2 results/rules_second_sample      # after judging every match
# second sample: 133/136 at 26; at 18, 76.8% without the rules and 93.6% with them (93.4% on the first sample);
# both samples: 24 with rules 96.2% [94.0-97.7], 18 with rules 93.5% [91.1-95.3]
```

## The results

- `dataset_results.jsonl` has one record per reference of the dataset. References with a DOI were run at
  threshold 26: `accepted`, `br` (the matched work), `score`, `query_type`, `fields`. References without a
  DOI were run at threshold 1000: `candidates`, the best candidate of each pass with its `score`, `br` and
  `fields`. They also have `ref`, the fields compared by the tool, and `ref_grobid`, the same fields after the
  GROBID merge, so that scores can be recomputed.
- `heldout_results.jsonl`: one record per reference with a DOI whose work is in Meta, one per DOI, DOI hidden.
  `hidden_doi` and `truth` give the right answer (the works of that DOI in Meta), and `doi_asserted_by` tells
  whether the DOI was inferred by Crossref (`crossref`, Table 7) or deposited by the publisher.
- `heldout_tool<t>_results.jsonl`: the Crossref-inferred references of the held-out with the tool as it runs
  at threshold *t*.
- `heldout_errors.csv`: each wrong match of the held-out, with the chosen record and the right one. The group
  was assigned by reading each case: `same_work_other_record` (a record without DOI from a scanned
  reference list, a second DOI of the same journal, a misspelled DOI), `other_version` (discussion paper,
  working paper, preprint, abstract) or `different_object` (preface, corrigendum, issue cover, summary,
  replication, other article).
- `random_sample/`: 2,000 references drawn uniformly from the 779 million references without a DOI of the
  dump (seed 7), in 20 Crossref-like files; `matches/` is the output of the tool (threshold 26, early stop),
  `citing_works.csv` the work citing each reference.
- `manual_check/judgements.csv`: the judgement of each of the 140 matches. The values are `correct`;
  `correct_record_without_doi`; `reprint_record` (the chapter in the record of a later reissue);
  `related_record` (an abstract of the article); `wrong`. Each judgement has a note.
- `manual_check/below_26/judgements.csv`: the same scale for the 219 matches added between thresholds 26 and 18
  (best candidate of the 30 November 2026 run of `run_thresholds.sh`). 72 are wrong: book reviews whose Meta
  record carries the reviewed book's title and author, chapters of the cited book, datasets of the cited article,
  and other works by the same author. 8 of the 89 matches at 22 points are wrong, 30 of the 76 at 21, and all 17
  at 17-18.
- `thresholds_report.txt`: accepted, wrong, recall and precision of the held-out, rate of the 914 and of the random
  sample, at every threshold from 26 to 16, for the best candidate with and without `partial_ratio` and for the
  early stop (one run per threshold). Both choices accept the same references. On the held-out the early stop
  loses 0.7 points of precision at 26, 1.0 at 24 and 9.7 at 18 (98.2% to 88.5%); part of its wrong records below
  22 are other records of the same work. The early-stop rows of Table 7b come instead from the tool itself
  (`heldout_tool<t>_results.jsonl`): 97.7% at 24, one wrong match fewer than the batch matcher.
- `early_stop_first_sample/judgements.csv`: the same scale as `manual_check/` for the 37 records that only one of the
  two choices takes on the random sample (32 references). With the 360 judgements of `rules_first_sample/`, every
  record chosen at thresholds 26-18 is judged.
- `fallback_first_sample/`, `fallback_second_sample/`: `judgements.csv` has the same scale for the 14 records (10
  and 4) that the fallback or a different GROBID answer chose and the judgements of `rules_*_sample/` did not
  cover; `side_by_side.txt` shows, for each, the candidates rejected before it and the rules they fired.
- `random_sample_2/`: the second sample, 2,000 references drawn in the same way with seed 8, no reference in
  common with the first; `citing_works.csv` as above.
- `rules_first_sample/`, `rules_second_sample/`: `judgements.csv` has the judgement of every match of the two
  samples from 16.2 points up with the best candidate (360 and 315), on the scale of `manual_check/`; the second
  was judged before the rules were applied. `meta_records.json` and `citing_years.json` cache the Meta records and
  the years of the citing works that the rules read.
- `tables_8_9.txt`: Tables 8 and 9 as printed by `tables_8_9.py`.
- `index_check_140.csv`: for each match, whether the Index already has the citation. The values are
  `present`, `citing_work_without_it` and `citing_work_absent`. The Index queried was that of 28 July 2026,
  which has the Crossref data of February 2026.
- `unmatchable.txt`: 47.9 million of the 779 million references without a DOI (6.15%) have no author, no
  title, no unstructured string and no DOI. They include 10.3 million empty ones and 28.6 million with the
  year only.

The original runs had Italian field names. The result files here carry the same values with English field
names, except for one placeholder value: `grobid_fields` is `none` instead of `nessuno` in 3 records, when
GROBID extracted no field. `tables.py` regenerates the original tables from them.
