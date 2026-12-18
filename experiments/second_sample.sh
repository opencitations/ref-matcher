#!/usr/bin/env bash
# The second random sample, which tests the rules of rules.py (frozen before it was drawn): 2,000 references without
# a DOI from the June 2026 dump with seed 8, the work citing each one, and the batch matcher with the best candidate
# (partial_ratio on, scores exact down to 16, as the run of 30 November 2026 on the first sample). Each step is
# skipped if its output is there: rerun after an interruption.
#   SRC=<no_doi_references.jsonl> OUT=<folder> TABLES=<Meta tables> bash experiments/second_sample.sh 2>&1 | tee -a second_sample.log
# Variables as in run_thresholds.sh: TMP, GROBID_CONFIG (GROBID 0.9.1), GROBID_THREADS, MEMORY, PY.
# Then, where the OpenCitations and Crossref APIs can be reached:
#   python rules.py side-by-side results/random_sample_2 <OUT>/sample_2_best_candidate results/rules_second_sample
#   (judge every match in judgements.csv)
#   python rules.py evaluate results/random_sample_2 results/rules_second_sample
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); REPO=$(dirname "$HERE")
SRC=${SRC:?set SRC}; OUT=${OUT:?set OUT}; TABLES=${TABLES:?set TABLES}
TMP=${TMP:-$OUT/duckdb_tmp}; GROBID_CONFIG=${GROBID_CONFIG:-$REPO/data/grobid/config.json}
GROBID_THREADS=${GROBID_THREADS:-4}; MEMORY=${MEMORY:-10GB}
PY=${PY:-uv run --project $REPO --with duckdb --with pyarrow python}
SAMPLE=$HERE/results/random_sample_2
SERVER=$(python3 -c "import json;print(json.load(open('$GROBID_CONFIG'))['grobid_server'])")
echo "== GROBID $SERVER, version $(curl -sf "$SERVER/api/version" || echo '?') $(date)"
curl -sf "$SERVER/api/isalive" >/dev/null || { echo "GROBID does not answer on $SERVER"; exit 1; }
mkdir -p "$OUT" "$TMP"
if [ "$(ls "$SAMPLE"/sample_*.json 2>/dev/null | wc -l)" -ne 20 ]; then
  echo "   drawing the sample (seed 8) $(date)"
  (cd "$HERE" && SEED=8 python3 random_sample.py draw "$SRC" "$SAMPLE" 2000)
fi
if [ ! -s "$SAMPLE/citing_works.csv" ]; then
  echo "   citing works $(date)"
  (cd "$HERE" && SEED=8 python3 random_sample.py citing "$SRC" "$SAMPLE" "$SAMPLE/citing_works.csv")
fi
# no reference of the first sample (seed 7) in the second: same citing work and same reference
python3 - "$HERE/results/random_sample/citing_works.csv" "$SAMPLE/citing_works.csv" "$HERE/results/random_sample" "$SAMPLE" <<'EOF'
import csv, json, sys
def keys(cw, folder):
    out = set()
    for r in csv.DictReader(open(cw, encoding='utf-8')):
        ref = json.load(open(f"{folder}/{r['file']}.json", encoding='utf-8'))['message']['reference'][int(r['reference_id'][4:]) - 1]
        out.add((r['citing_work'], json.dumps(ref, sort_keys=True)))
    return out
common = keys(sys.argv[1], sys.argv[3]) & keys(sys.argv[2], sys.argv[4])
print(f'   references in both samples: {len(common)}')
EOF
RUN=$OUT/sample_2_best_candidate
if ls "$RUN"/*_matches.csv >/dev/null 2>&1 && [ "$(ls "$RUN"/*_matches.csv | wc -l)" -eq 20 ]; then
  echo "   matcher: done"
else
  echo "   matcher, best candidate $(date)"
  (cd "$REPO" && nice -n 10 $PY script/batch/match_bulk.py "$SAMPLE" "$RUN" --tables "$TABLES" \
      --grobid-config "$GROBID_CONFIG" --grobid-batch 100 --grobid-threads "$GROBID_THREADS" --best-candidate \
      --min-candidate-score 14.4 --processes 4 --threads 4 --memory "$MEMORY" --temp "$TMP")
fi
echo "   matches accepted at threshold 26: $(cat "$RUN"/*_matches.csv | grep -vc '^reference_id')"
echo "== done $(date)"
