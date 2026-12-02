"""Early stop against best candidate on the first random sample (results/random_sample, seed 7), at thresholds 26-18.

The tool stops at the first candidate reaching the threshold, in query order; the paper's thresholds come from the
best candidate. Both accept the same references, but they can choose a different record. The run of
run_thresholds.sh (30 November - 1 December 2026, folder esiti_v2 on the server) has the best candidate
(sample_with_partial) and one early-stop run per threshold (sample_early_stop_<t>). The records chosen by either
mode are judged in results/rules_first_sample/judgements.csv, except those chosen by only one mode, which are judged
here.

    python early_stop.py side-by-side <run_thresholds.sh folder> <out_dir>
        the (reference, record) pairs chosen by one mode and not yet judged: downloads the Meta records (API, cached
        in meta_records.json) and writes side_by_side.txt, with both choices for each reference, and
        judgements.csv with an empty judgement column (not overwritten if it is there).
    python early_stop.py evaluate <run_thresholds.sh folder> <out_dir>
        with judgements.csv filled in: precision of the two modes at each threshold, written to evaluation.txt.
"""
import csv
import glob
import json
import os
import re
import sys

import rules
from common import wilson

HERE = os.path.dirname(os.path.abspath(__file__))
SAMPLE = os.path.join(HERE, 'results', 'random_sample')
FIRST = os.path.join(HERE, 'results', 'rules_first_sample', 'judgements.csv')
THRESHOLDS = (26, 24, 22, 20, 18)


def outcomes(folder, below):
    """{(file, ref_k): (score, br, doi, query)}: the matches and, with below=True, the best candidate of the
    unmatched references."""
    out = {}
    for p in glob.glob(os.path.join(folder, '*_matches.csv')):
        f = os.path.basename(p)[:-len('_matches.csv')]
        for r in csv.DictReader(open(p, encoding='utf-8')):
            out[f, r['reference_id']] = (float(r['score']), r['meta_id'], r['matched_doi'], r['query_type'])
        if below:
            for r in csv.DictReader(open(p[:-4] + '_unmatched.csv', encoding='utf-8')):
                if r['best_score'] not in ('', 'N/A', 'None') and r['candidate_meta_id'] not in ('', 'N/A'):
                    out[f, r['reference_id']] = (float(r['best_score']), r['candidate_meta_id'], r['candidate_doi'],
                                                 r['candidate_query_type'])
    return out


def choices(runs):
    """{t: (best candidate accepted at t, early stop at t)}."""
    best = outcomes(os.path.join(runs, 'sample_with_partial'), True)
    return {t: ({k: v for k, v in best.items() if v[0] >= 0.9 * t},
                outcomes(os.path.join(runs, f'sample_early_stop_{t}'), False)) for t in THRESHOLDS}


def judgements(out_dir):
    j = {}
    for p in (FIRST, os.path.join(out_dir, 'judgements.csv')):
        if os.path.exists(p):
            for r in csv.DictReader(open(p, encoding='utf-8')):
                j[r['file'], r['reference_id'], r['meta_id']] = r['judgement']
    return j


def side_by_side(runs, out_dir):
    ch, judged = choices(runs), judgements(FIRST)
    diff, todo = {}, {}
    for t, (bc, es) in ch.items():
        for k, v in es.items():
            if bc[k][1] != v[1]:
                diff.setdefault(k, []).append(t)
                for side, x in (('early stop', v), ('best candidate', bc[k])):
                    if (*k, x[1]) not in judged:
                        todo.setdefault((*k, x[1]), [x, set()])[1].add(f'{side} {t}')
    os.makedirs(out_dir, exist_ok=True)
    omid = lambda br: br.rsplit('/', 1)[1]
    meta = rules.cached(os.path.join(out_dir, 'meta_records.json'),
                        sorted({omid(br) for t in ch for d in ch[t] for k, v in d.items() if k in diff
                                for br in [v[1]]}), lambda o: rules.fetch(rules.META_API + o))
    refs = rules.references(SAMPLE)

    def show(br):
        m = (meta.get(omid(br)) or [{}])[0]
        authors = '; '.join(a.split('[')[0].strip() for a in (m.get('author') or '').split('; ')[:3])
        return (f"{m.get('title')} | {authors} | {m.get('pub_date')} | {re.sub(r' \[.*', '', m.get('venue') or '')[:70]}"
                f" | v.{m.get('volume')} p.{m.get('page')} | {m.get('type')}")
    with open(os.path.join(out_dir, 'side_by_side.txt'), 'w', encoding='utf-8') as f:
        for k in sorted(diff):
            ref = refs[k]
            f.write(f"== {k[0]}/{k[1]}, thresholds where the two modes differ: {diff[k]}\n")
            fields = {x: ref[x] for x in ('author', 'year', 'article-title', 'volume-title', 'journal-title', 'volume',
                                          'first-page') if ref.get(x)}
            if fields:
                f.write('  FIELDS: ' + json.dumps(fields, ensure_ascii=False)[:400] + '\n')
            if ref.get('unstructured'):
                f.write('  TEXT: ' + ref['unstructured'][:400] + '\n')
            seen = set()
            for t in diff[k]:
                for side, x in (('early stop', ch[t][1][k]), ('best candidate', ch[t][0][k])):
                    if x[1] not in seen:
                        seen.add(x[1])
                        f.write(f"  {side} {t}: {x[0]:g} {x[3]} {omid(x[1])} {x[2] or 'no DOI'} "
                                f"[{judged.get((*k, x[1]), 'TO JUDGE')}]\n     {show(x[1])}\n")
            f.write('\n')
    path = os.path.join(out_dir, 'judgements.csv')
    if not os.path.exists(path):
        with open(path, 'w', newline='', encoding='utf-8') as f:
            w = csv.writer(f)
            w.writerow(['file', 'reference_id', 'meta_id', 'score', 'query_type', 'matched_doi', 'where', 'judgement',
                        'note'])
            for (fl, ref, br), (x, where) in sorted(todo.items()):
                w.writerow([fl, ref, br, x[0], x[3], x[2], ' '.join(sorted(where)), '', ''])
    print(f'{len(diff)} references where the two modes differ, {len(todo)} records to judge, in {out_dir}')


def evaluate(runs, out_dir):
    ch, j = choices(runs), judgements(out_dir)
    lines = ['precision (any record of the right work) on the first random sample, without the rules of rules.py',
             'threshold  records that differ  best candidate  early stop']
    for t, (bc, es) in ch.items():
        cells = []
        for d in (bc, es):
            got = [j.get((*k, v[1]), '') for k, v in d.items()]
            if not all(got):
                sys.exit(f'threshold {t}: {got.count("")} records without a judgement; run side-by-side and judge them')
            k, n = sum(g != 'wrong' for g in got), len(got)
            cells.append(f'{k}/{n} {wilson(k, n)}')
        lines.append(f'{t:>9}  {sum(es[k][1] != bc[k][1] for k in es):>19}  {cells[0]:<28}  {cells[1]}')
    print('\n'.join(lines))
    open(os.path.join(out_dir, 'evaluation.txt'), 'w', encoding='utf-8').write('\n'.join(lines) + '\n')


if __name__ == '__main__':
    a = sys.argv[1:]
    if a[:1] == ['side-by-side'] and len(a) == 3:
        side_by_side(*a[1:])
    elif a[:1] == ['evaluate'] and len(a) == 3:
        evaluate(*a[1:])
    else:
        sys.exit(__doc__)
