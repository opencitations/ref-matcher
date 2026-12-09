# Experiments of the paper

This folder holds the scripts and data behind the evaluation in the paper *A pipeline for matching
bibliographic references with incomplete metadata: experiments with Crossref and OpenCitations*. It also
holds the checks added in the second review round. Every table and number can be regenerated from the files
in `results/`. The runs that produced those files need OpenCitations Meta and GROBID; the scripts that turn
them into tables do not.

## Conditions of the runs

| | |
|---|---|
| Tool | this repository, commit `6934a87` (7-8 October 2026); `--no-title-partial-ratio` (default off) was added later |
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
| Precision per reference of Table 4 (99.80% and 98.90%) | `script/evaluation.py per_ref_metrics` | the same two folders |
| Table 5, failures; Table 6, type of cited work; Table 7, held-out; Table 8, projection; breakdown of the rejected candidates | `paper_runs.py`, then `tables.py` | `dataset_results.jsonl`, `heldout_results.jsonl`, `heldout_tool26_results.jsonl`, `heldout_tool24_results.jsonl` → `tables.txt` |
| Wrong matches of the held-out in three groups | `heldout_errors.py` | `heldout_errors.csv` |
| Random sample of 2,000 references from the dump | `random_sample.py` | `random_sample/` (sample, matches of the tool, citing works) |
| Manual check of its 140 matches | `manual_check.py` | `manual_check/` (`judgements.csv`, `side_by_side.txt`, `meta_records.json`) |
| Manual check of the 219 matches it adds from threshold 26 down to 18 | `manual_check.py` | `manual_check/below_26/` (same files) |
| Matches already in the OpenCitations Index | `index_check.py` | `index_check_input.csv`, `index_check_140.csv` |
| References without a DOI that no matcher can link | `unmatchable.py` | `unmatchable.txt` |
| Every threshold on the held-out, the 914 and the random sample: best candidate with and without `partial_ratio`, early stop | `run_thresholds.sh`, `thresholds.py` | `thresholds_report.txt` (run of 1 December 2026, GROBID 0.9.1) |
| Early stop against best candidate on the random sample, the records chosen by only one of them judged by hand | `early_stop.py` | `early_stop_first_sample/` (`judgements.csv`, `side_by_side.txt`, `meta_records.json`, `evaluation.txt`) |
| The five rules applied as a filter to the output of any run (their integration into the pipeline is under development) | `apply_rules.py` (imports `rules.py`, which stays unchanged) | writes the kept matches and `rules_applied.csv` in the folder given |
| The rules with a fallback to the next candidate instead of no match, on both random samples | `fallback_runs.sh` (`match_bulk.py --top-candidates 5`), `fallback.py` | `fallback_first_sample/`, `fallback_second_sample/` |
| Five rules against wrong matches below 24 points, frozen on 1 December 2026; their test on a second random sample (seed 8) | `rules.py`, `second_sample.sh` | `rules_first_sample/` (where they were written), `random_sample_2/`, `rules_second_sample/` |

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
python tables.py                          # Tables 5-8 and the breakdown -> results/tables.txt
python heldout_errors.py                  # wrong matches of the held-out, precision under three criteria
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
# the runs behind Tables 5-8 (OpenCitations Meta at ENDPOINT, GROBID 0.9.1)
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
  22 are other records of the same work.
- `early_stop_first_sample/judgements.csv`: the same scale as `manual_check/` for the 37 records that only one of the
  two choices takes on the random sample (32 references). With the 360 judgements of `rules_first_sample/`, every
  record chosen at thresholds 26-18 is judged.
- `fallback_first_sample/`, `fallback_second_sample/`: `judgements.csv` has the same scale for the 14 records (10
  and 4) that the fallback or a different GROBID answer chose and the judgements of `rules_*_sample/` did not
  cover; `side_by_side.txt` shows, for each, the candidates rejected before it and the rules they fired.
- `index_check_140.csv`: for each match, whether the Index already has the citation. The values are
  `present`, `citing_work_without_it` and `citing_work_absent`. The Index queried was that of 28 July 2026,
  which has the Crossref data of February 2026.
- `unmatchable.txt`: 47.9 million of the 779 million references without a DOI (6.15%) have no author, no
  title, no unstructured string and no DOI. They include 10.3 million empty ones and 28.6 million with the
  year only.

The original runs had Italian field names. The result files here carry the same values with English field
names, except for one placeholder value: `grobid_fields` is `none` instead of `nessuno` in 3 records, when
GROBID extracted no field. `tables.py` regenerates the original tables from them.
