"""The rules of rules.py with a fallback: when they reject the best candidate, take the next one instead of no match.

With the rules, a reference whose best candidate (below 24 points) fires a rule is left without a match. Here the
next candidate works are tried in order of score: the first one that reaches 0.9 x threshold and fires no rule is
accepted (rules apply below 24 points only, as in rules.py). The candidates come from match_bulk.py
--best-candidate --top-candidates 5 (<file>_candidates.csv, run by fallback_runs.sh on both random samples). As in
the threshold tables, the run is at threshold 26 and the lower thresholds filter its scores: pass 2 (GROBID) only
for the references without a match from 23.4 points in pass 1. The candidate list of a reference is that of pass 1
if pass 1 reached 23.4 points, otherwise the candidates of both passes, by score (pass 1 first on a tie, as in
match_bulk.py).

    python fallback.py side-by-side <sample_dir> <run_dir> <judged_dir> <out_dir>
        the records the three choices take at thresholds 24-18 (best candidate, rules, rules with fallback) and
        that judged_dir/judgements.csv (rules.py) has not judged yet: Meta records (API, cached in
        meta_records.json), citing years (Crossref, cached in citing_years.json), side_by_side.txt and
        judgements.csv with an empty judgement column (not overwritten if it is there).
    python fallback.py evaluate <sample_dir> <run_dir> <judged_dir> <out_dir>
        with every record judged: precision and projection of the three choices at each threshold, and what the
        fallback adds; written to evaluation.txt.

First sample: results/random_sample, results/rules_first_sample; second: results/random_sample_2,
results/rules_second_sample.
"""
import csv
import glob
import json
import os
import re
import shutil
import sys

import rules
from common import POPULATION, wilson

THRESHOLDS = (24, 22, 20, 18)
ACCEPT_26 = 0.9 * 26


def candidates(run_dir):
    """{(file, ref_k): [candidate, ...]} in the order the fallback tries them; a candidate is a dict with score,
    meta_id, matched_doi, query_type."""
    out = {}
    for p in sorted(glob.glob(os.path.join(run_dir, '*_candidates.csv'))):
        f = os.path.basename(p)[:-len('_candidates.csv')]
        per = {}
        for r in csv.DictReader(open(p, encoding='utf-8')):
            r['score'] = float(r['score'])
            per.setdefault(r['reference_id'], {}).setdefault(int(r['pass']), []).append(r)
        for ref, passes in per.items():
            p1, p2 = passes.get(1, []), passes.get(2, [])
            if p1 and p1[0]['score'] >= ACCEPT_26:
                lst = p1
            else:
                best = {}
                for c in p1 + p2:                     # pass 1 first: on a tie its candidate stays ahead
                    if c['meta_id'] not in best or c['score'] > best[c['meta_id']]['score']:
                        best[c['meta_id']] = c
                lst = sorted(best.values(), key=lambda c: -c['score'])   # stable: ties keep pass 1 first
            out[f, ref] = lst
    return out


class Context:
    """References, Meta records and citing years, to apply the rules to any candidate."""

    def __init__(self, sample_dir, judged_dir, out_dir, cands):
        self.refs = rules.references(sample_dir)
        self.citing = {(r['file'], r['reference_id']): r['citing_work_doi'] for r in
                       csv.DictReader(open(os.path.join(sample_dir, 'citing_works.csv'), encoding='utf-8'))}
        os.makedirs(out_dir, exist_ok=True)
        for name in ('meta_records.json', 'citing_years.json'):     # start from what judged_dir already has
            src, dst = os.path.join(judged_dir, name), os.path.join(out_dir, name)
            if os.path.exists(src) and not os.path.exists(dst):
                shutil.copy(src, dst)
        # only what the rules can look at: candidates from 16.2 points (the lowest accepted) below 24
        ruled = {k: [c for c in lst if rules.LOWEST <= c['score'] < rules.BELOW] for k, lst in cands.items()}
        ruled = {k: v for k, v in ruled.items() if v}
        omids = sorted({c['meta_id'].rsplit('/', 1)[1] for lst in ruled.values() for c in lst} |
                       {lst[0]['meta_id'].rsplit('/', 1)[1] for lst in cands.values()
                        if lst and lst[0]['score'] >= rules.LOWEST})
        self.meta = rules.cached(os.path.join(out_dir, 'meta_records.json'), omids,
                                 lambda o: rules.fetch(rules.META_API + o))

        def issued(doi):
            m = rules.fetch(rules.CROSSREF_API + doi)
            return ((m or {}).get('message', {}).get('issued') or {}).get('date-parts', [[None]])[0][0]
        dois = sorted({self.citing.get(k) for k in ruled} - {None, ''})
        self.years = rules.cached(os.path.join(out_dir, 'citing_years.json'), dois, issued)

    def record(self, c):
        return (self.meta.get(c['meta_id'].rsplit('/', 1)[1]) or [{}])[0]

    def fired(self, key, c):
        if c['score'] >= rules.BELOW:
            return []
        cy = self.years.get(self.citing.get(key))
        return [k for k, f in rules.RULES.items() if f(c, self.refs[key], self.record(c), cy)]


def choices(ctx, cands, t):
    """{key: (best candidate, with the rules, with the rules and the fallback)} at threshold t; None = no match."""
    out = {}
    for key, lst in cands.items():
        ok = [c for c in lst if c['score'] >= 0.9 * t]
        if not ok:
            continue
        best = ok[0]
        rule = None if ctx.fired(key, best) else best
        fall = next((c for c in ok if not ctx.fired(key, c)), None)
        out[key] = (best, rule, fall)
    return out


def judged(*paths):
    j = {}
    for p in paths:
        if os.path.exists(p):
            for r in csv.DictReader(open(p, encoding='utf-8')):
                if r['judgement']:
                    j[r['file'], r['reference_id'], r['meta_id']] = r['judgement']
    return j


def side_by_side(sample_dir, run_dir, judged_dir, out_dir):
    cands = candidates(run_dir)
    ctx = Context(sample_dir, judged_dir, out_dir, cands)
    old = judged(os.path.join(judged_dir, 'judgements.csv'))
    todo = {}
    for t in THRESHOLDS:
        for key, ch in choices(ctx, cands, t).items():
            for name, c in zip(('best', 'rules', 'fallback'), ch):
                if c and (*key, c['meta_id']) not in old:
                    todo.setdefault((*key, c['meta_id']), [c, set()])[1].add(f'{name} {t}')
    rows = sorted(todo.items(), key=lambda kv: (kv[0][0], int(kv[0][1][4:])))
    with open(os.path.join(out_dir, 'side_by_side.txt'), 'w', encoding='utf-8') as f:
        for n, ((fl, ref_id, br), (c, where)) in enumerate(rows, 1):
            ref, m = ctx.refs[fl, ref_id], ctx.record(c)
            lst = cands[fl, ref_id]
            f.write(f"#{n} {fl}/{ref_id} score {c['score']:g} {c['query_type']} (rank {lst.index(c) + 1} of "
                    f"{len(lst)}; {', '.join(sorted(where))})\n")
            fields = {k: ref[k] for k in ('author', 'year', 'article-title', 'volume-title', 'journal-title',
                                          'volume', 'first-page') if ref.get(k)}
            if fields:
                f.write('  FIELDS: ' + json.dumps(fields, ensure_ascii=False)[:300] + '\n')
            if ref.get('unstructured'):
                f.write('  TEXT: ' + ref['unstructured'][:300] + '\n')
            authors = '; '.join(a.split('[')[0].strip() for a in (m.get('author') or '').split('; ')[:3])
            f.write(f"  META: {(m.get('title') or '')[:140]} | {authors[:80]} | {m.get('pub_date')} | "
                    f"{re.sub(r' \[.*', '', m.get('venue') or '')[:60]} | v.{m.get('volume')} p.{m.get('page')} | "
                    f"{m.get('type')} | {c['matched_doi'] or 'no DOI'}\n")
            for r in lst[:lst.index(c)]:          # the candidates rejected before it
                rm = ctx.record(r)
                f.write(f"  rejected: {r['score']:g} {(rm.get('title') or '')[:90]} | {rm.get('type')} | rules "
                        f"{''.join(ctx.fired((fl, ref_id), r))} [{old.get((fl, ref_id, r['meta_id']), '?')}]\n")
            f.write('\n')
    path = os.path.join(out_dir, 'judgements.csv')
    if not os.path.exists(path):
        with open(path, 'w', newline='', encoding='utf-8') as f:
            w = csv.writer(f)
            w.writerow(['n', 'file', 'reference_id', 'meta_id', 'score', 'query_type', 'matched_doi', 'where',
                        'judgement', 'note'])
            for n, ((fl, ref_id, br), (c, where)) in enumerate(rows, 1):
                w.writerow([n, fl, ref_id, br, c['score'], c['query_type'], c['matched_doi'],
                            ' '.join(sorted(where)), '', ''])
    print(f'{len(rows)} records to judge in {out_dir}/judgements.csv, reading side_by_side.txt')


def evaluate(sample_dir, run_dir, judged_dir, out_dir):
    cands = candidates(run_dir)
    ctx = Context(sample_dir, judged_dir, out_dir, cands)
    j = judged(os.path.join(judged_dir, 'judgements.csv'), os.path.join(out_dir, 'judgements.csv'))
    n_refs = len(ctx.refs)
    lines = [f'{n_refs} references; precision (any record of the right work), projection on {POPULATION:,}']
    for t in THRESHOLDS:
        ch = choices(ctx, cands, t)
        for i, name in enumerate(('best candidate', 'rules', 'rules + fallback')):
            got = [(k, c) for k, v in ch.items() if (c := v[i])]
            judg = [j.get((*k, c['meta_id'])) for k, c in got]
            if None in judg:
                sys.exit(f'threshold {t}, {name}: {judg.count(None)} records without a judgement: run side-by-side')
            k, n = sum(x != 'wrong' for x in judg), len(judg)
            lines.append(f'  {t} {name:<17} {k:>4}/{n:<4} {wilson(k, n)}  right {POPULATION * k / n_refs / 1e6:.1f}M, '
                         f'wrong {POPULATION * (n - k) / n_refs / 1e6:.1f}M')
        res = [j[(*k, v[2]['meta_id'])] for k, v in ch.items() if v[1] is None and v[2]]
        lines.append(f'     the fallback finds a match for {len(res)} references the rules leave without one: '
                     f'{sum(x != "wrong" for x in res)} right, {res.count("wrong")} wrong')
    print('\n'.join(lines))
    open(os.path.join(out_dir, 'evaluation.txt'), 'w', encoding='utf-8').write('\n'.join(lines) + '\n')


if __name__ == '__main__':
    a = sys.argv[1:]
    if a[:1] == ['side-by-side'] and len(a) == 5:
        side_by_side(*a[1:])
    elif a[:1] == ['evaluate'] and len(a) == 5:
        evaluate(*a[1:])
    else:
        sys.exit(__doc__)
