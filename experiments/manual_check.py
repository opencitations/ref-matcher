"""Manual check of the matches of the random sample (results/random_sample).

    python manual_check.py side-by-side   joins each match with its reference, downloads the matched work from
                                          the OpenCitations Meta API (cached in meta_records.json) and writes
                                          side_by_side.txt: the reference and the Meta work, one under the other
    python manual_check.py summary        the judgements of judgements.csv: counts and precision with the 95%
                                          Wilson interval, under the two criteria

judgements.csv has one row per match, in the order of side_by_side.txt (n), with the judgement given by reading
each case: correct; correct_record_without_doi (the right work, in a Meta record that has no DOI);
reprint_record (the right chapter, in the record of a later reissue of the book); related_record (the record of
an abstract of the article, ChemInform, instead of the article); wrong (a different work), with a note.
"""
import csv
import glob
import json
import os
import re
import sys
import time
import urllib.request
from collections import Counter

from common import RESULTS, wilson

SAMPLE = os.path.join(RESULTS, 'random_sample')
OUT = os.path.join(RESULTS, 'manual_check')
META_API = 'https://api.opencitations.net/meta/v1/metadata/omid:br/'


def matches():
    """The matches of the tool on the sample, each with its reference (ref_N = the N-th reference of the file)."""
    rows = []
    for p in sorted(glob.glob(os.path.join(SAMPLE, 'sample_*.json'))):
        refs = json.load(open(p, encoding='utf-8'))['message']['reference']
        base = os.path.basename(p)[:-5]
        for row in csv.DictReader(open(os.path.join(SAMPLE, 'matches', base + '_matches.csv'), encoding='utf-8')):
            rows.append({'file': base, 'ref': refs[int(row['reference_id'].split('_')[1]) - 1], **row})
    return rows


def meta_records(rows):
    """The Meta record of each matched work (API, cached; the cache is written after each request)."""
    path = os.path.join(OUT, 'meta_records.json')
    meta = json.load(open(path, encoding='utf-8')) if os.path.exists(path) else {}
    for r in rows:
        omid = r['meta_id'].rsplit('/', 1)[1]
        if meta.get(omid):
            continue
        req = urllib.request.Request(META_API + omid, headers={'User-Agent': 'ref-matcher-check'})
        for _ in range(3):
            try:
                meta[omid] = json.load(urllib.request.urlopen(req, timeout=30))
                break
            except Exception:
                meta[omid] = None
                time.sleep(3)
        json.dump(meta, open(path, 'w', encoding='utf-8'), ensure_ascii=False)
        time.sleep(0.3)
    return meta


def cut(s, n):
    s = (s or '').replace('\n', ' ')
    return s if len(s) <= n else s[:n] + '…'


def side_by_side():
    rows = matches()
    meta = meta_records(rows)
    with open(os.path.join(OUT, 'side_by_side.txt'), 'w', encoding='utf-8') as f:
        for n, r in enumerate(rows, 1):
            ref, m = r['ref'], (meta.get(r['meta_id'].rsplit('/', 1)[1]) or [{}])[0]
            authors = '; '.join(a.split('[')[0].strip() for a in (m.get('author') or '').split('; ')[:3])
            f.write(f"#{n} {r['file']}/{r['reference_id']} score {r['score']} {r['query_type']}\n")
            fields = {k: ref.get(k) for k in ('author', 'year', 'article-title', 'volume-title', 'journal-title',
                                              'volume', 'first-page') if ref.get(k)}
            if fields:
                f.write('  REF:  ' + cut(json.dumps(fields, ensure_ascii=False), 330) + '\n')
            if ref.get('unstructured'):
                f.write('  TEXT: ' + cut(ref['unstructured'], 330) + '\n')
            f.write(f"  META: {cut(m.get('title'), 160)} | {cut(authors, 90)} | {m.get('pub_date')} | "
                    f"{cut(re.sub(r' \[.*', '', m.get('venue') or ''), 70)} | v.{m.get('volume')} p.{m.get('page')} | "
                    f"{m.get('type')} | {r['matched_doi'] or 'no DOI'}\n\n")
    print(f'{len(rows)} matches in {os.path.join(OUT, "side_by_side.txt")}')


def summary():
    rows = list(csv.DictReader(open(os.path.join(OUT, 'judgements.csv'), encoding='utf-8')))
    c = Counter(r['judgement'] for r in rows)
    for k in ('correct', 'correct_record_without_doi', 'reprint_record', 'related_record', 'wrong'):
        print(f'{k:<28}{c[k]:>5}')
    n, wrong, loose = len(rows), c['wrong'], c['reprint_record'] + c['related_record']
    print(f'\nprecision, any record of the right work: {n - wrong}/{n} {wilson(n - wrong, n)}')
    print(f'precision, strict (reprint and related records wrong): {n - wrong - loose}/{n} {wilson(n - wrong - loose, n)}')
    bands = Counter()
    for r in rows:
        s = int(r['score'])
        bands[('24-26' if s <= 26 else '27-30' if s <= 30 else '31-33'), r['judgement'] == 'wrong'] += 1
    print('\nby score: ' + ', '.join(f'{b}: {bands[b, False] + bands[b, True]} matches, {bands[b, True]} wrong'
                                      for b in ('24-26', '27-30', '31-33')))


if __name__ == '__main__':
    {'side-by-side': side_by_side, 'summary': summary}.get(sys.argv[1] if len(sys.argv) > 1 else '',
                                                           lambda: sys.exit(__doc__))()
