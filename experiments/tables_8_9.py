"""Tables 8 and 9 of the paper: the two random samples of the dump together (4,000 references without a DOI).

    python tables_8_9.py            -> prints them and writes results/tables_8_9.txt

Table 8: identification rate and precision at each threshold (best candidate), with 95% Wilson intervals, and the
projection on the references without a DOI of the dump: correct links = N x correct / 4,000, new links = correct
links x the share of correct matches not yet in the OpenCitations Index (index_check_140.csv, measured at the
default threshold). Table 9: the same with the five rules of rules.py, which apply only below 24 points.

Reads only results/: the judgement of every match (rules_first_sample/, rules_second_sample/), the Meta records and
the years of the citing works cached there, the samples and their citing works. Precision counts any record of the
cited work as correct (every judgement but "wrong").
"""
import csv
import json
import os

import rules
from common import POPULATION, RESULTS, wilson

SAMPLES = (('random_sample', 'rules_first_sample'), ('random_sample_2', 'rules_second_sample'))
THRESHOLDS = (26, 24, 22, 20, 18)


def judged(sample, judgements):
    """[(score, wrong, fired)] for every judged match of a sample, with the rules that fire on it."""
    folder = os.path.join(RESULTS, judgements)
    refs = rules.references(os.path.join(RESULTS, sample))
    meta = json.load(open(os.path.join(folder, 'meta_records.json'), encoding='utf-8'))
    years = json.load(open(os.path.join(folder, 'citing_years.json'), encoding='utf-8'))
    citing = {(r['file'], r['reference_id']): r['citing_work_doi'] for r in
              csv.DictReader(open(os.path.join(RESULTS, sample, 'citing_works.csv'), encoding='utf-8'))}
    out = []
    for r in csv.DictReader(open(os.path.join(folder, 'judgements.csv'), encoding='utf-8')):
        key = (r['file'], r['reference_id'])
        score = float(r['score'])
        m = (meta.get(r['meta_id'].rsplit('/', 1)[1]) or [{}])[0]
        fired = score < rules.BELOW and any(f(r, refs[key], m, years.get(citing.get(key))) for f in rules.RULES.values())
        out.append((score, r['judgement'] == 'wrong', fired))
    return out, len(refs)


def main():
    rows, n_refs = [], 0
    for sample, judgements in SAMPLES:
        r, n = judged(sample, judgements)
        rows += r
        n_refs += n
    index = list(csv.DictReader(open(os.path.join(RESULTS, 'index_check_140.csv'), encoding='utf-8')))
    correct = [r for r in index if r['judgement'] != 'wrong']
    share_new = sum(r['outcome'] != 'present' for r in correct) / len(correct)
    lines = [f'{n_refs:,} references (two random samples), projection on {POPULATION:,}; share of new links '
             f'{100 * share_new:.1f}% ({sum(r["outcome"] != "present" for r in correct)} of {len(correct)} correct '
             f'matches not in the Index)', '',
             'TABLE 8 - best candidate, without the rules',
             'threshold  accepted  correct  rate                 precision            correct links  new links']
    stats = {}
    for t in THRESHOLDS:
        for rules_on in (False, True):
            acc = [r for r in rows if r[0] >= 0.9 * t and not (rules_on and r[2])]
            k, n = sum(not r[1] for r in acc), len(acc)
            stats[t, rules_on] = (n, k)
        n, k = stats[t, False]
        lines.append(f'{t:>9}  {n:>8}  {k:>7}  {wilson(n, n_refs):<19}  {wilson(k, n):<19}  '
                     f'{POPULATION * k / n_refs / 1e6:>12.1f}M  {POPULATION * k / n_refs * share_new / 1e6:>8.0f}M')
    lines += ['', 'TABLE 9 - effect of the rules (without -> with)',
              'threshold  precision without     precision with        correct links      incorrect links    new links']
    for t in THRESHOLDS:
        (n0, k0), (n1, k1) = stats[t, False], stats[t, True]
        c0, c1 = POPULATION * k0 / n_refs / 1e6, POPULATION * k1 / n_refs / 1e6
        w0, w1 = POPULATION * (n0 - k0) / n_refs / 1e6, POPULATION * (n1 - k1) / n_refs / 1e6
        lines.append(f'{t:>9}  {wilson(k0, n0):<20}  {wilson(k1, n1):<20}  {c0:>6.1f}M -> {c1:.1f}M  '
                     f'{w0:>6.1f}M -> {w1:.1f}M  {c0 * share_new:>4.0f}M -> {c1 * share_new:.0f}M')
    print('\n'.join(lines))
    open(os.path.join(RESULTS, 'tables_8_9.txt'), 'w', encoding='utf-8').write('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
