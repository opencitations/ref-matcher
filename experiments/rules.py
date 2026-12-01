"""Five rules against wrong matches below 24 points, frozen on 1 December 2026 and tested on a second random sample.

The rules were written by reading the 219 matches that the paper's random sample (results/random_sample, seed 7)
adds going from threshold 26 down to 18 (results/manual_check/below_26). On that sample they raise the precision at
threshold 18 from 79.2% to 93.4%, but they were tuned on it. They are tested on a second sample of 2,000 references
drawn from the same dump with seed 8 (results/random_sample_2), whose matches are judged by hand BEFORE the rules
are applied. This file must not change after the second sample is drawn: its commit date is the proof.

Each rule applies only to a match scoring below 24 points (the matches that a threshold below 26 adds); the matches
from 24 points up are never touched. A match is dropped if any rule fires.
  A  book review: the reference looks like a book (a volume title or a publisher, no journal and no article title)
     and the Meta record is a journal article; or the DOI is a Choice review (10.5860/choice).
  B  title contained in another: the structured title of the reference (article title, or volume title when there
     is no journal) has a plain ratio below 85 with both the whole Meta title and its part before the first
     colon, full stop or question mark: the title points came only from partial_ratio or token_set_ratio.
  C  title not in the string: the match was found by title (author_title) and fewer than 80% of the words (3 letters
     or more) of the Meta title, before its first colon, are in the reference's unstructured string.
  D  impossible date: the Meta record was published more than a year after the citing work, and it is not a book or
     a chapter (reprints and reissues of books are often later and right).
  V  other journal: the match was found without the title, the reference has a journal title and the Meta record a
     venue, and they differ (fewer than 60% of the words of the journal title are prefixes of a word of the venue,
     or the other way round, and token_set_ratio below 60).

    python rules.py side-by-side <sample_dir> <run_dir> <out_dir>
        every match of the run (match_bulk.py --best-candidate) scoring at least 0.9 x 18: the matches and the best
        candidate of each unmatched reference. Downloads the Meta records (API, cached in meta_records.json) and
        writes side_by_side.txt and judgements.csv with an empty judgement column, without saying what the rules do.
    python rules.py evaluate <sample_dir> <out_dir>
        with judgements.csv filled in (correct, correct_record_without_doi, reprint_record, related_record, wrong):
        downloads the year of each citing work (Crossref API, cached in citing_years.json) and prints, for each
        threshold, the precision with and without the rules and what each rule drops.

<sample_dir> holds the sample files and citing_works.csv (random_sample.py citing). The first sample is evaluated
with results/rules_first_sample/ (its 359 judged matches, plus the one the tool's early stop had not accepted).
"""
import csv
import glob
import json
import os
import re
import sys
import time
import unicodedata
import urllib.request

from rapidfuzz import fuzz

from common import POPULATION, wilson

LOWEST = 0.9 * 18          # the lowest score accepted at threshold 18
BELOW = 24                 # the rules apply below this score
META_API = 'https://api.opencitations.net/meta/v1/metadata/omid:br/'
CROSSREF_API = 'https://api.crossref.org/works/'
AGENT = {'User-Agent': 'ref-matcher-check'}
JUDGEMENTS = ('correct', 'correct_record_without_doi', 'reprint_record', 'related_record', 'wrong')

PUBLISHER = re.compile(
    r'\b(Press|Verlag|Publish\w*|Books|Routledge|Wiley|Springer|Elsevier|Sage|SAGE|Academic|Kluwer|Earthscan|Longman|'
    r'Harcourt|Prentice|Beacon|Polity|Garland|Carocci|Pergamon|Dorsey|Mohr|Macmillan|Norton|Penguin|Blackwell|Brill|'
    r'Nauka|Simon & Schuster|Willan|Wadsworth|McGraw|Addison|Pearson)\b|\b(eds?\.|edn|edition|Hrsg|\(Ed\.\)|\(Eds\.\))',
    re.I)
BOOKISH = {'book', 'book chapter', 'edited book', 'monograph', 'reference book', 'reference entry', 'book part',
           'book section', ''}


def plain(s):
    return ''.join(c for c in unicodedata.normalize('NFKD', s or '') if not unicodedata.combining(c)).lower()


def words(s):
    return [w for w in re.findall(r'[a-z0-9]+', plain(s)) if len(w) > 2]


def norm(s):
    return re.sub(r'\s+', ' ', re.sub(r'[^\w\s]', ' ', (s or '').lower())).strip()


def head(title):
    return re.split(r'[:.?]\s', title)[0]


def year(date):
    m = re.match(r'\d{4}', date or '')
    return int(m.group()) if m else None


def booklike(ref):
    if ref.get('journal-title') or ref.get('article-title'):
        return False
    if ref.get('volume-title'):
        return True
    return bool(PUBLISHER.search(ref.get('unstructured') or ''))


def rule_a(match, ref, meta, citing_year):
    return (booklike(ref) and meta.get('type') == 'journal article') or \
        (match['matched_doi'] or '').startswith('10.5860/choice')


def rule_b(match, ref, meta, citing_year):
    t = ref.get('article-title') or (ref.get('volume-title') if not ref.get('journal-title') else None)
    if not t or not meta.get('title'):
        return False
    a = norm(t)
    return max(fuzz.ratio(a, norm(meta['title'])), fuzz.ratio(a, norm(head(meta['title'])))) < 85


def rule_c(match, ref, meta, citing_year):
    u = ref.get('unstructured')
    if match['query_type'] != 'author_title' or not u or not meta.get('title'):
        return False
    t, s = words(head(meta['title'])), set(words(u))
    return bool(t) and sum(w in s for w in t) / len(t) < 0.8


def rule_d(match, ref, meta, citing_year):
    y = year(meta.get('pub_date'))
    return bool(citing_year and y and y > citing_year + 1) and (meta.get('type') or '') not in BOOKISH


def rule_v(match, ref, meta, citing_year):
    jt, venue = ref.get('journal-title'), re.sub(r'\s*\[.*', '', meta.get('venue') or '')
    if match['query_type'] == 'author_title' or not jt or not venue:
        return False
    a, b = words(jt), words(venue)
    prefixes = sum(any(x.startswith(w) or w.startswith(x) for x in b) for w in a) / max(len(a), 1)
    return prefixes < 0.6 and fuzz.token_set_ratio(plain(jt), plain(venue)) < 60


RULES = {'A': rule_a, 'B': rule_b, 'C': rule_c, 'D': rule_d, 'V': rule_v}


def fetch(url):
    for attempt in range(3):
        try:
            return json.load(urllib.request.urlopen(urllib.request.Request(url, headers=AGENT), timeout=30))
        except Exception:
            time.sleep(3 * (attempt + 1))
    return None


def cached(path, keys, get):
    store = json.load(open(path, encoding='utf-8')) if os.path.exists(path) else {}
    for i, k in enumerate(k for k in keys if k not in store):
        store[k] = get(k)
        if i % 20 == 0:
            json.dump(store, open(path, 'w', encoding='utf-8'), ensure_ascii=False)
        time.sleep(0.3)
    json.dump(store, open(path, 'w', encoding='utf-8'), ensure_ascii=False)
    return store


def references(sample_dir):
    refs = {}
    for p in sorted(glob.glob(os.path.join(sample_dir, 'sample_*.json'))):
        f = os.path.basename(p)[:-5]
        for i, r in enumerate(json.load(open(p, encoding='utf-8'))['message']['reference'], 1):
            refs[f, f'ref_{i}'] = r
    return refs


def side_by_side(sample_dir, run_dir, out_dir):
    refs = references(sample_dir)
    rows = []
    for p in sorted(glob.glob(os.path.join(run_dir, '*_matches.csv'))):
        f = os.path.basename(p)[:-len('_matches.csv')]
        for r in csv.DictReader(open(p, encoding='utf-8')):
            rows.append({'file': f, 'reference_id': r['reference_id'], 'score': r['score'], 'query_type': r['query_type'],
                         'meta_id': r['meta_id'], 'matched_doi': r['matched_doi']})
        for r in csv.DictReader(open(p[:-4] + '_unmatched.csv', encoding='utf-8')):
            if r['best_score'] not in ('', 'N/A', 'None') and r['candidate_meta_id'] not in ('', 'N/A') \
                    and float(r['best_score']) >= LOWEST:
                rows.append({'file': f, 'reference_id': r['reference_id'], 'score': r['best_score'],
                             'query_type': r['candidate_query_type'], 'meta_id': r['candidate_meta_id'],
                             'matched_doi': r['candidate_doi']})
    rows.sort(key=lambda r: (-float(r['score']), r['file'], int(r['reference_id'][4:])))
    os.makedirs(out_dir, exist_ok=True)
    meta = cached(os.path.join(out_dir, 'meta_records.json'), [r['meta_id'].rsplit('/', 1)[1] for r in rows],
                  lambda omid: fetch(META_API + omid))

    def cut(s, n):
        s = (s or '').replace('\n', ' ')
        return s if len(s) <= n else s[:n] + '…'
    with open(os.path.join(out_dir, 'side_by_side.txt'), 'w', encoding='utf-8') as f:
        for n, r in enumerate(rows, 1):
            ref, m = refs[r['file'], r['reference_id']], (meta.get(r['meta_id'].rsplit('/', 1)[1]) or [{}])[0]
            authors = '; '.join(a.split('[')[0].strip() for a in (m.get('author') or '').split('; ')[:3])
            f.write(f"#{n} {r['file']}/{r['reference_id']} score {r['score']} {r['query_type']}\n")
            fields = {k: ref[k] for k in ('author', 'year', 'article-title', 'volume-title', 'journal-title', 'volume',
                                          'first-page') if ref.get(k)}
            if fields:
                f.write('  FIELDS: ' + cut(json.dumps(fields, ensure_ascii=False), 300) + '\n')
            if ref.get('unstructured'):
                f.write('  TEXT: ' + cut(ref['unstructured'], 300) + '\n')
            f.write(f"  META: {cut(m.get('title'), 140)} | {cut(authors, 80)} | {m.get('pub_date')} | "
                    f"{cut(re.sub(r' \[.*', '', m.get('venue') or ''), 60)} | v.{m.get('volume')} p.{m.get('page')} | "
                    f"{m.get('type')} | {r['matched_doi'] or 'no DOI'}\n\n")
    with open(os.path.join(out_dir, 'judgements.csv'), 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=['n', *rows[0], 'judgement', 'note'])
        w.writeheader()
        w.writerows({'n': n, **r, 'judgement': '', 'note': ''} for n, r in enumerate(rows, 1))
    print(f"{len(rows)} matches from {LOWEST} points ({sum(float(r['score']) < BELOW for r in rows)} below {BELOW}) "
          f"in {out_dir}: judge them in judgements.csv, reading side_by_side.txt")


def evaluate(sample_dir, out_dir):
    refs = references(sample_dir)
    rows = list(csv.DictReader(open(os.path.join(out_dir, 'judgements.csv'), encoding='utf-8')))
    missing = [r['n'] for r in rows if r['judgement'] not in JUDGEMENTS]
    if missing:
        sys.exit(f'{len(missing)} matches without a valid judgement, e.g. n = {missing[:10]}')
    meta = json.load(open(os.path.join(out_dir, 'meta_records.json'), encoding='utf-8'))
    citing = {(r['file'], r['reference_id']): r['citing_work_doi']
              for r in csv.DictReader(open(os.path.join(sample_dir, 'citing_works.csv'), encoding='utf-8'))}
    dois = sorted({citing.get((r['file'], r['reference_id'])) for r in rows} - {None, ''})

    def issued(doi):
        m = fetch(CROSSREF_API + doi)
        return ((m or {}).get('message', {}).get('issued') or {}).get('date-parts', [[None]])[0][0]
    years = cached(os.path.join(out_dir, 'citing_years.json'), dois, issued)
    n_refs = len(refs)
    fired = {}
    for r in rows:
        m = (meta.get(r['meta_id'].rsplit('/', 1)[1]) or [{}])[0]
        cy = years.get(citing.get((r['file'], r['reference_id'])))
        ref = refs[r['file'], r['reference_id']]
        fired[r['n']] = [k for k, f in RULES.items() if float(r['score']) < BELOW and f(r, ref, m, cy)]
    wrong = lambda r: r['judgement'] == 'wrong'
    below = [r for r in rows if float(r['score']) < BELOW]
    print(f'{len(rows)} judged matches from {LOWEST} points on {n_refs} references; {len(below)} below {BELOW}, '
          f'{sum(map(wrong, below))} of them wrong')
    print('\neach rule alone, below 24 points: wrong dropped / right dropped')
    for k in RULES:
        hit = [r for r in below if k in fired[r['n']]]
        print(f'  {k}: {sum(map(wrong, hit)):>3} / {sum(not wrong(r) for r in hit)}')
    hit = [r for r in below if fired[r['n']]]
    print(f'  all: {sum(map(wrong, hit)):>3} / {sum(not wrong(r) for r in hit)}')
    print(f'\nprecision (any record of the right work) at each threshold; projection on {POPULATION:,} references')
    for t in (26, 24, 22, 20, 18):
        for name, use in (('without rules', False), ('with rules', True)):
            acc = [r for r in rows if float(r['score']) >= 0.9 * t and not (use and fired[r['n']])]
            k, n = sum(not wrong(r) for r in acc), len(acc)
            print(f'  {t} {name:<14} {k:>4}/{n:<4} {wilson(k, n)}  right {POPULATION * k / n_refs / 1e6:.0f}M, '
                  f'wrong {POPULATION * (n - k) / n_refs / 1e6:.1f}M')
            if t == 26:
                break
    print('\nright matches dropped by the rules:')
    for r in hit:
        if not wrong(r):
            print(f"  #{r['n']} {r['file']}/{r['reference_id']} {r['score']} rules {''.join(fired[r['n']])}: {r['note']}")


if __name__ == '__main__':
    a = sys.argv[1:]
    if a[:1] == ['side-by-side'] and len(a) == 4:
        side_by_side(*a[1:])
    elif a[:1] == ['evaluate'] and len(a) == 3:
        evaluate(*a[1:])
    else:
        sys.exit(__doc__)
