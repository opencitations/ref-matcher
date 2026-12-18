"""The wrong matches of the held-out (Table 7) divided into three groups, and the precision under three criteria.

    python heldout_errors.py

results/heldout_errors.csv has one row per wrong match: the record chosen by the matcher and the record of the
hidden DOI (title, date, DOI and type in Meta), and a group assigned by reading each case:
  same_work_other_record   the same article in another record of Meta: a record without DOI created from a
                           scanned reference list, a second DOI of the same journal (JSTOR and publisher,
                           10.1037// and 10.1037/), a misspelled DOI
  other_version            another version of the same work: discussion paper, working paper, preprint, abstract
  different_object         a different object: preface, corrigendum, issue cover, summary, replication, other article
Configurations: best_candidate_<t> (the best candidate of each pass, as in Table 7) and early_stop_<t> (the tool as
it runs, results/heldout_tool<t>_results.jsonl), at thresholds 26 and 24. The accepted matches are counted from the
results of paper_runs.py.
"""
import csv
import os
from collections import Counter

from common import RESULTS, accepted, read_jsonl, results

GROUPS = ('same_work_other_record', 'other_version', 'different_object')
heldout = [r for r in read_jsonl(results('heldout')) if r.get('doi_asserted_by') == 'crossref']
ids = {r['id'] for r in heldout}
rows = list(csv.DictReader(open(os.path.join(RESULTS, 'heldout_errors.csv'), encoding='utf-8')))


def n_accepted(conf):
    kind, t = conf.rsplit('_', 1)
    t = int(t)
    if kind == 'best_candidate':
        return sum(accepted(r, t)[0] for r in heldout)
    return sum(1 for r in read_jsonl(results(f'heldout_tool{t}')) if r['id'] in ids and r.get('br'))


print(f"{'configuration':<20}{'accepted':>9}{'wrong':>7}{'same work':>11}{'version':>9}{'different':>11}"
      f"{'strict':>9}{'+same work':>12}{'+version':>10}")
for conf in ('best_candidate_26', 'early_stop_26', 'best_candidate_24', 'early_stop_24'):
    c = Counter(r['group'] for r in rows if r['configuration'] == conf)
    acc, wrong = n_accepted(conf), sum(c.values())
    print(f"{conf:<20}{acc:>9}{wrong:>7}{c[GROUPS[0]]:>11}{c[GROUPS[1]]:>9}{c[GROUPS[2]]:>11}"
          f"{100 * (acc - wrong) / acc:>8.1f}%{100 * (acc - c[GROUPS[1]] - c[GROUPS[2]]) / acc:>11.1f}%"
          f"{100 * (acc - c[GROUPS[2]]) / acc:>9.1f}%")
print('\nstrict: only the record of the hidden DOI is correct; +same work: another record of the same article is '
      'correct too; +version: other versions of the work are correct too')
