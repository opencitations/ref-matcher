#!/usr/bin/env bash
# The six runs of thresholds.py (held-out, the 914 references without a DOI, the random sample; with and without
# partial_ratio), then the report. Each run is skipped if its output is complete: rerun after an interruption.
#   OUT=<folder> TABLES=<Meta tables> bash experiments/run_thresholds.sh 2>&1 | tee -a thresholds.log
# Variables: OUT (results folder), TABLES (Meta's Parquet tables, script/batch/export_meta_tables.sh), TMP (DuckDB
# temporary files: a folder of its own, not shared with another run), GROBID_CONFIG (GROBID 0.9.1, as in the
# paper; default data/grobid/config.json), GROBID_THREADS (default 4), MEMORY (default 10GB), PY (the Python that runs
# match_bulk.py, which needs the tool's dependencies plus duckdb and pyarrow; default: uv with the repository's project).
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
[ -s "$OUT/inputs/heldout/heldout.json" ] || (cd "$HERE" && python3 thresholds.py prepare "$OUT")
for input in heldout without_doi sample; do
  case $input in sample) IN=$HERE/results/random_sample ;; *) IN=$OUT/inputs/$input ;; esac
  for v in with_partial without_partial; do
    RUN=$OUT/${input}_$v
    if ls "$RUN"/*_matches.csv >/dev/null 2>&1 && [ "$(ls "$RUN"/*_matches.csv | wc -l)" -eq "$(ls "$IN"/*.json | wc -l)" ]; then
      echo "   $input $v: done"; continue
    fi
    EXTRA=""; [ $v = without_partial ] && EXTRA="--no-title-partial-ratio"
    echo "   $input $v $(date)"
    (cd "$REPO" && nice -n 10 $PY script/batch/match_bulk.py "$IN" "$RUN" --tables "$TABLES" \
        --grobid-config "$GROBID_CONFIG" --grobid-batch 100 --grobid-threads "$GROBID_THREADS" --best-candidate \
        --min-candidate-score 14.4 --processes 4 --threads 4 --memory "$MEMORY" --temp "$TMP" $EXTRA)
  done
done
(cd "$HERE" && python3 thresholds.py evaluate "$OUT")
echo "== done $(date)"
