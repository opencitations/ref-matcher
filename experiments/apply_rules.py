"""Applies the five rules of rules.py to the output of a run, as a filter: the matches below 24 points that fire a
rule are dropped. rules.py measures the rules (side by side for the manual check, precision with the judgements) and
must not change, because its commit (43911f6) fixed them before the second random sample was drawn; this script only
imports them. Their integration into the pipeline itself is under development.

    python apply_rules.py <input_dir> <run_dir> <out_dir> [--threshold 18] [--citing citing_works.csv] [--cache <dir>]

<input_dir>   the Crossref JSON files given to the pipeline (one {"message": {"reference": [...]}} per file)
<run_dir>     the output of match_bulk.py (or of the tool) on them: <file>_matches.csv and
              <file>_matches_unmatched.csv. Below the run's threshold the best candidate of each unmatched reference
              is used, so for thresholds under 26 the run needs --best-candidate and --min-candidate-score 14.4, as
              for the paper's tables. The tool's own unmatched file does not name the candidate: with the tool, only
              its matches are filtered, so run it at the threshold to apply.
--threshold   the threshold to apply (default 18): a match is accepted from 0.9 x threshold points, then filtered.
--citing      a CSV with file, reference_id, citing_work_doi, when the input files are not the citing works
              themselves (as in the random samples, results/random_sample*/citing_works.csv). Without it, each input
              file is taken as the Crossref record of the citing work, and its year is read from the file.
--cache       where the Meta records (meta_records.json) and the years of the citing works (citing_years.json) are
              kept between runs (default: <out_dir>). Both are downloaded from the public APIs when missing.

Writes <out_dir>/<file>_matches.csv with the matches kept (the columns of match_bulk.py) and
<out_dir>/rules_applied.csv with every match from 0.9 x threshold points, the rules it fires and whether it is kept.

On the two random samples of the paper, at threshold 18, it keeps 287 and 249 matches, of which 268 and 233 are
correct according to the manual judgements (93.4% and 93.6%), as rules.py evaluate.
"""
import argparse
import csv
import glob
import json
import os
import sys

import rules

COLUMNS = ['reference_id', 'article_title', 'matched_title', 'score', 'matched_doi', 'meta_id', 'query_type']


def read_input(input_dir):
    """{(file, ref_k): reference} and {file: (its DOI, its year)} from the Crossref JSON files."""
    refs, works = {}, {}
    for p in sorted(glob.glob(os.path.join(input_dir, '*.json'))):
        f = os.path.basename(p)[:-5]
        msg = json.load(open(p, encoding='utf-8'))['message']
        for i, r in enumerate(msg.get('reference', []), 1):
            refs[f, f'ref_{i}'] = r
        parts = (msg.get('issued') or msg.get('published') or {}).get('date-parts') or [[None]]
        works[f] = (msg.get('DOI'), parts[0][0])
    return refs, works


def read_run(run_dir, threshold):
    """The matches the run accepts at `threshold`: its matches and, below the run's own threshold, the best
    candidate of each unmatched reference (as rules.py side-by-side and the paper's tables)."""
    rows = []
    for p in sorted(glob.glob(os.path.join(run_dir, '*_matches.csv'))):
        f = os.path.basename(p)[:-len('_matches.csv')]
        for r in csv.DictReader(open(p, encoding='utf-8')):
            if float(r['score']) >= 0.9 * threshold:
                rows.append({'file': f, **{k: r[k] for k in COLUMNS}})
        u = p[:-4] + '_unmatched.csv'
        if not os.path.exists(u):
            continue
        reader = csv.DictReader(open(u, encoding='utf-8'))
        if 'candidate_meta_id' not in (reader.fieldnames or []):
            continue          # the tool's own unmatched file has the best score but not the candidate: only the matches
        for r in reader:
            if r['best_score'] in ('', 'N/A', 'None') or r['candidate_meta_id'] in ('', 'N/A'):
                continue
            if float(r['best_score']) >= 0.9 * threshold:
                rows.append({'file': f, 'reference_id': r['reference_id'], 'article_title': 'N/A',
                             'matched_title': r['candidate_title'], 'score': r['best_score'],
                             'matched_doi': r['candidate_doi'], 'meta_id': r['candidate_meta_id'],
                             'query_type': r['candidate_query_type']})
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('input_dir')
    ap.add_argument('run_dir')
    ap.add_argument('out_dir')
    ap.add_argument('--threshold', type=float, default=18)
    ap.add_argument('--citing')
    ap.add_argument('--cache')
    a = ap.parse_args()
    cache = a.cache or a.out_dir
    os.makedirs(a.out_dir, exist_ok=True)
    os.makedirs(cache, exist_ok=True)
    refs, works = read_input(a.input_dir)
    rows = read_run(a.run_dir, a.threshold)
    below = [r for r in rows if float(r['score']) < rules.BELOW]      # the rules look only at these

    meta = rules.cached(os.path.join(cache, 'meta_records.json'),
                        sorted({r['meta_id'].rsplit('/', 1)[1] for r in below}),
                        lambda o: rules.fetch(rules.META_API + o))
    if a.citing:
        doi_of = {(r['file'], r['reference_id']): r['citing_work_doi']
                  for r in csv.DictReader(open(a.citing, encoding='utf-8'))}

        def issued(doi):
            m = rules.fetch(rules.CROSSREF_API + doi)
            return ((m or {}).get('message', {}).get('issued') or {}).get('date-parts', [[None]])[0][0]
        years = rules.cached(os.path.join(cache, 'citing_years.json'),
                             sorted({doi_of.get((r['file'], r['reference_id'])) for r in below} - {None, ''}), issued)
        citing_year = lambda r: years.get(doi_of.get((r['file'], r['reference_id'])))
    else:
        citing_year = lambda r: works.get(r['file'], (None, None))[1]

    kept, report = {}, []
    for r in rows:
        fired = []
        if float(r['score']) < rules.BELOW:
            m = (meta.get(r['meta_id'].rsplit('/', 1)[1]) or [{}])[0]
            ref = refs.get((r['file'], r['reference_id']))
            if ref is None:
                sys.exit(f"{r['file']}/{r['reference_id']} is in the run but not in {a.input_dir}")
            fired = [k for k, f in rules.RULES.items() if f(r, ref, m, citing_year(r))]
        report.append({**r, 'rules': ''.join(fired), 'kept': 'no' if fired else 'yes'})
        if not fired:
            kept.setdefault(r['file'], []).append(r)
    for f in sorted({r['file'] for r in rows} | {os.path.basename(p)[:-len('_matches.csv')]
                                                  for p in glob.glob(os.path.join(a.run_dir, '*_matches.csv'))}):
        with open(os.path.join(a.out_dir, f'{f}_matches.csv'), 'w', newline='', encoding='utf-8') as fh:
            w = csv.DictWriter(fh, COLUMNS, extrasaction='ignore')
            w.writeheader()
            w.writerows(kept.get(f, []))
    with open(os.path.join(a.out_dir, 'rules_applied.csv'), 'w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, ['file', *COLUMNS, 'rules', 'kept'])
        w.writeheader()
        w.writerows(report)
    n_kept = sum(len(v) for v in kept.values())
    print(f'threshold {a.threshold:g}: {len(rows)} matches from {0.9 * a.threshold:.1f} points, {len(below)} below '
          f'{rules.BELOW}; the rules drop {len(rows) - n_kept}, {n_kept} kept, in {a.out_dir}')


if __name__ == '__main__':
    main()
