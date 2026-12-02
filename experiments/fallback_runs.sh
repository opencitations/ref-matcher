#!/usr/bin/env bash
# The batch matcher on both random samples (seed 7 and 8) with the best candidate and the 5 best candidate works of
# each reference (match_bulk.py --top-candidates 5), for fallback.py: when the rules reject the best candidate, is
# the next one right? Same settings as the runs of 30 November and 1 December 2026 (partial_ratio on, scores exact
# down to 16). Each run is skipped if its 20 candidate files are there: rerun after an interruption.
#   OUT=<folder> TABLES=<Meta tables> GROBID_CONFIG=<config of a GROBID 0.9.1> bash experiments/fallback_runs.sh 2>&1 | tee -a fallback.log
# Variables as in run_thresholds.sh: TMP, GROBID_THREADS, MEMORY, PY.
# Then, where the OpenCitations and Crossref APIs can be reached:
#   python fallback.py side-by-side results/random_sample <OUT>/sample_1_top results/rules_first_sample results/fallback_first_sample
#   python fallback.py side-by-side results/random_sample_2 <OUT>/sample_2_top results/rules_second_sample results/fallback_second_sample
#   (judge the new records in judgements.csv), then the same two commands with evaluate
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); REPO=$(dirname "$HERE")
OUT=${OUT:?set OUT}; TABLES=${TABLES:?set TABLES}
TMP=${TMP:-$OUT/duckdb_tmp}; GROBID_CONFIG=${GROBID_CONFIG:-$REPO/data/grobid/config.json}
GROBID_THREADS=${GROBID_THREADS:-4}; MEMORY=${MEMORY:-10GB}
PY=${PY:-uv run --project $REPO --with duckdb --with pyarrow python}
SERVER=$(python3 -c "import json;print(json.load(open('$GROBID_CONFIG'))['grobid_server'])")
echo "== GROBID $SERVER, version $(curl -sf "$SERVER/api/version" || echo '?') $(date)"
curl -sf "$SERVER/api/isalive" >/dev/null || { echo "GROBID does not answer on $SERVER"; exit 1; }
mkdir -p "$OUT" "$TMP"
for n in 1 2; do
  case $n in 1) SAMPLE=$HERE/results/random_sample ;; 2) SAMPLE=$HERE/results/random_sample_2 ;; esac
  [ "$(ls "$SAMPLE"/sample_*.json 2>/dev/null | wc -l)" -eq 20 ] || { echo "sample $n missing in $SAMPLE"; exit 1; }
  RUN=$OUT/sample_${n}_top
  if [ "$(ls "$RUN"/*_candidates.csv 2>/dev/null | wc -l)" -eq 20 ] && [ "$(ls "$RUN"/*_matches.csv | wc -l)" -eq 20 ]; then
    echo "   sample $n: done"; continue
  fi
  echo "   sample $n, best candidate and 5 candidates $(date)"
  (cd "$REPO" && nice -n 10 $PY script/batch/match_bulk.py "$SAMPLE" "$RUN" --tables "$TABLES" \
      --grobid-config "$GROBID_CONFIG" --grobid-batch 100 --grobid-threads "$GROBID_THREADS" --best-candidate \
      --min-candidate-score 14.4 --top-candidates 5 --processes 4 --threads 4 --memory "$MEMORY" --temp "$TMP")
  echo "   sample $n: matches at threshold 26: $(cat "$RUN"/*_matches.csv | grep -vc '^reference_id'), " \
       "candidate rows: $(cat "$RUN"/*_candidates.csv | grep -vc '^reference_id')"
done
echo "== done $(date)"
