"""Every threshold from 16 to 26 on the held-out, on the 914 references without a DOI of the paper's sample and on
the random sample, with the batch matcher (script/batch/match_bulk.py), with and without partial_ratio in the
title similarity. run_thresholds.sh runs everything in order.

    python thresholds.py prepare <out>     -> <out>/inputs/heldout/heldout.json (the 3,463 references of the
                                             held-out, DOI removed, ref_k = line k of results/heldout_results.jsonl)
                                             and <out>/inputs/without_doi/without_doi.json (the 914 references
                                             without a DOI); the random sample is results/random_sample
    python thresholds.py evaluate <out>    -> <out>/report.txt: for each input, with and without partial_ratio and
                                             for each threshold: accepted, wrong, recall and precision (held-out);
                                             rate with 95% CI (914: bootstrap over the 88 publications; random
                                             sample: Wilson); projection on POPULATION; the references whose outcome
                                             changes without partial_ratio
    python thresholds.py dump-rate <dir>   the rate of a dump run (match_bulk.py --batches) at thresholds 26 and 24
                                             over the batches done (one row per occurrence)

Rule as in tables.py: at threshold t the match or the best candidate is accepted if it scores >= 0.9 x t. The
runs use --best-candidate and --min-candidate-score 14.4, so the scores below the threshold are exact down to 16.
"""
import csv
import glob
import json
import os
import random
import sys
from collections import defaultdict

from common import DATASET, POPULATION, RESULTS, THRESHOLDS, read_jsonl, results, wilson

VARIANTS = ('with_partial', 'without_partial')
INPUTS = ('heldout', 'without_doi', 'sample')
HELDOUT = read_jsonl(results('heldout'))
WITHOUT_DOI = [r for r in read_jsonl(results('dataset')) if not r.get('has_doi')]


def write_input(records, folder, name):
    cache, refs = {}, []
    for r in records:
        f, i = r['id'].split('/ref_')
        if f not in cache:
            cache[f] = json.load(open(os.path.join(DATASET, f + '.json'), encoding='utf-8'))['message']['reference']
        ref = dict(cache[f][int(i) - 1])
        ref.pop('DOI', None)
        refs.append(ref)
    os.makedirs(folder, exist_ok=True)
    json.dump({'message': {'DOI': name, 'reference': refs}},
              open(os.path.join(folder, name + '.json'), 'w', encoding='utf-8'))
    print(f'{len(refs)} references in {folder}/{name}.json')


def prepare(out):
    write_input(HELDOUT, os.path.join(out, 'inputs', 'heldout'), 'heldout')
    write_input(WITHOUT_DOI, os.path.join(out, 'inputs', 'without_doi'), 'without_doi')


def run_outcomes(folder):
    """{(file, ref_k): (score, br, matched title)} from a match_bulk.py output folder."""
    out = {}
    for p in glob.glob(os.path.join(folder, '*_matches.csv')):
        f = os.path.basename(p)[:-len('_matches.csv')]
        for r in csv.DictReader(open(p, encoding='utf-8')):
            out[f, r['reference_id']] = (float(r['score']), r['meta_id'], r['matched_title'])
        for r in csv.DictReader(open(p[:-4] + '_unmatched.csv', encoding='utf-8')):
            if r['best_score'] not in ('', 'N/A', 'None') and r.get('candidate_meta_id') not in ('', 'N/A', None):
                out[f, r['reference_id']] = (float(r['best_score']), r['candidate_meta_id'], r.get('candidate_title', ''))
    return out


def acc(outcome, t):
    return outcome[1] if outcome and outcome[0] >= 0.9 * t else None


def evaluate(out):
    lines = []

    def say(s=''):
        lines.append(s)
        print(s)
    run = {(i, v): run_outcomes(os.path.join(out, f'{i}_{v}')) for i in INPUTS for v in VARIANTS}
    prec = {}
    for title, keep in (('DOI inferred by Crossref (Table 7)', lambda r: r.get('doi_asserted_by') == 'crossref'),
                        ('DOI deposited by the publisher (control)', lambda r: r.get('doi_asserted_by') != 'crossref')):
        idx = [(k, r) for k, r in enumerate(HELDOUT, 1) if keep(r)]
        say(f'HELD-OUT, {title}: {len(idx)} references. accepted / wrong / recall / precision')
        for v in VARIANTS:
            cells = []
            for t in THRESHOLDS:
                a = ok = 0
                for k, r in idx:
                    br = acc(run['heldout', v].get(('heldout', f'ref_{k}')), t)
                    if br:
                        a += 1
                        ok += br in r['truth']
                if title.startswith('DOI inferred'):
                    prec[v, t] = ok / a if a else 0
                cells.append(f'{t}: {a}/{a - ok}/{100 * ok / len(idx):.1f}/{100 * ok / max(a, 1):.1f}')
            say(f'  {v:<16} ' + '  '.join(cells))
        say()
    pubs = defaultdict(list)
    for k, r in enumerate(WITHOUT_DOI, 1):
        pubs[r['id'].split('/')[0]].append(k)
    pubs = list(pubs.values())
    say(f"914 WITHOUT DOI (the paper's sample): rate (95% CI, bootstrap over {len(pubs)} publications)")
    for v in VARIANTS:
        cells = []
        for t in THRESHOLDS:
            hit = {k: acc(run['without_doi', v].get(('without_doi', f'ref_{k}')), t) is not None
                   for k in range(1, len(WITHOUT_DOI) + 1)}
            rng, vals = random.Random(7), []
            for _ in range(10000):
                s = [pubs[rng.randrange(len(pubs))] for _ in pubs]
                vals.append(sum(hit[k] for p in s for k in p) / sum(len(p) for p in s))
            vals.sort()
            cells.append(f'{t}: {100 * sum(hit.values()) / len(WITHOUT_DOI):.1f}% [{100 * vals[250]:.1f}-{100 * vals[9750]:.1f}]')
        say(f'  {v:<16} ' + '  '.join(cells))
    say()
    n = sum(len(json.load(open(p, encoding='utf-8'))['message']['reference'])
            for p in glob.glob(os.path.join(RESULTS, 'random_sample', 'sample_*.json')))
    say(f'RANDOM SAMPLE ({n} references of the June 2026 dump): rate (95% Wilson CI), projection on {POPULATION:,}, '
        f'correct links with the held-out precision of the same variant')
    for v in VARIANTS:
        for t in THRESHOLDS:
            k = sum(acc(o, t) is not None for o in run['sample', v].values())
            p = prec.get((v, t), float('nan'))
            say(f'  {v:<16} threshold {t}: {k:>4} of {n}, {wilson(k, n)}, {POPULATION * k / n / 1e6:.0f}M identified, '
                f'{POPULATION * k / n * p / 1e6:.0f}M correct (precision {100 * p:.1f}%)')
    say()
    say('REFERENCES WHOSE OUTCOME CHANGES WITHOUT partial_ratio (thresholds 26, 24, 20): to read')
    for i in ('sample', 'without_doi', 'heldout'):
        a, b = run[i, 'with_partial'], run[i, 'without_partial']
        for key in sorted(set(a) | set(b)):
            for t in (26, 24, 20):
                ea, eb = acc(a.get(key), t), acc(b.get(key), t)
                if ea != eb:
                    say(f"  {i} {key[0]}/{key[1]} threshold {t}: {ea} -> {eb} | with: {(a.get(key) or ('', '', ''))[2][:70]!r} "
                        f"| without: {(b.get(key) or ('', '', ''))[2][:70]!r}")
                    break
    with open(os.path.join(out, 'report.txt'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')


def dump_rate(folder):
    """One file at a time (all together, DuckDB hits 'Too many open files'). Standard library only."""
    csv.field_size_limit(sys.maxsize)
    nm = nu = n24 = batches = 0
    for m in sorted(glob.glob(os.path.join(folder, '*_matches.csv'))):
        u = m[:-4] + '_unmatched.csv'
        if not os.path.exists(u):
            continue                                       # batch being written
        with open(m, encoding='utf-8', newline='') as f:
            nm += sum(1 for _ in csv.reader(f)) - 1
        with open(u, encoding='utf-8', newline='') as f:
            r = csv.reader(f)
            head = next(r)
            k = head.index('best_score')
            for row in r:
                nu += 1
                try:
                    n24 += float(row[k]) >= 21.6
                except (ValueError, IndexError):
                    pass
        batches += 1
    tot = nm + nu
    print(f'{batches} batches, {tot:,} occurrences')
    print(f'threshold 26: {nm:,} linked, {100 * nm / tot:.2f}% -> {POPULATION * nm / tot / 1e6:.1f}M on the dump')
    print(f'threshold 24: {nm + n24:,} linked, {100 * (nm + n24) / tot:.2f}% -> {POPULATION * (nm + n24) / tot / 1e6:.1f}M on the dump')


if __name__ == '__main__':
    commands = {'prepare': prepare, 'evaluate': evaluate, 'dump-rate': dump_rate}
    if len(sys.argv) == 3 and sys.argv[1] in commands:
        commands[sys.argv[1]](sys.argv[2])
    else:
        sys.exit(__doc__)
