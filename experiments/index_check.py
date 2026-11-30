"""Are the matches of the random sample already citations in the OpenCitations Index? (read only)

    python index_check.py build       -> results/index_check_input.csv: for each match of the manual check
                                         (results/manual_check/judgements.csv), the citing work
                                         (results/random_sample/citing_works.csv) and the matched work
    python index_check.py check       -> results/index_check_140.csv: one API request per citing work
    python index_check.py summary     counts by judgement and outcome

For each citing work, https://api.opencitations.net/index/v2/references/doi:<citing> gives the works it cites
in the Index; the outcome of each match is:
    present                    the Index has the citation (same DOI or same OMID)
    citing_work_without_it     the Index has references of the citing work, but not this one
    citing_work_absent         the Index has no reference of the citing work at all
    api_error                  the API did not answer
The API allows 180 requests a minute: at most 150 are sent. Optional token: OC_TOKEN. The Index queried for the
paper (28 July 2026) contains the Crossref data of February 2026; the dump is of June 2026.
"""
import csv
import http.client
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter

from common import RESULTS

API = 'https://api.opencitations.net/index/v2/references/doi:'
INPUT = os.path.join(RESULTS, 'index_check_input.csv')
OUTPUT = os.path.join(RESULTS, 'index_check_140.csv')
COLS = ['n', 'reference', 'judgement', 'query_type', 'citing_work_doi', 'cited_doi', 'cited_omid', 'score']
OUTCOMES = ('present', 'citing_work_without_it', 'citing_work_absent', 'api_error')


def build():
    citing = {(r['file'], r['reference_id']): (r['citing_work_doi'] or '').lower()
              for r in csv.DictReader(open(os.path.join(RESULTS, 'random_sample', 'citing_works.csv'), encoding='utf-8'))}
    rows = list(csv.DictReader(open(os.path.join(RESULTS, 'manual_check', 'judgements.csv'), encoding='utf-8')))
    with open(INPUT, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, COLS)
        w.writeheader()
        for r in rows:
            doi = citing.get((r['file'], r['reference_id']), '')
            if not doi:
                continue
            w.writerow({'n': r['n'], 'reference': f"{r['file']}/{r['reference_id']}", 'judgement': r['judgement'],
                        'query_type': r['query_type'], 'citing_work_doi': doi,
                        'cited_doi': '' if r['matched_doi'] in ('', 'N/A') else r['matched_doi'],
                        'cited_omid': r['meta_id'], 'score': r['score']})
    print(f'{INPUT}: {len(rows)} matches')


def omid(x):
    """'https://w3id.org/oc/meta/br/0612' or 'omid:br/0612' -> 'br/0612'."""
    x = (x or '').strip()
    return x[x.rfind('br/'):] if 'br/' in x else ''


def cited(doi, token):
    """(cited DOIs, cited OMIDs) of a citing work in the Index, or None if the API does not answer."""
    req = urllib.request.Request(API + urllib.parse.quote(doi, safe='/'),
                                 headers={'Accept': 'application/json', 'User-Agent': 'ref-matcher-check'}
                                 | ({'authorization': token} if token else {}))
    for attempt in range(5):
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                rows = json.load(r)
            break
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return set(), set()
            if e.code not in (429, 500, 502, 503, 504) or attempt == 4:
                raise
        except (urllib.error.URLError, TimeoutError, ConnectionError, http.client.IncompleteRead) as e:
            if attempt == 2:
                print(f'  API error on {doi}: {e!r}', flush=True)
                return None
        time.sleep(30 * (attempt + 1))
    dois, omids = set(), set()
    for r in rows:
        for t in r.get('cited', '').split():
            if t.startswith('doi:'):
                dois.add(t[4:].lower())
            elif t.startswith('omid:'):
                omids.add(omid(t))
    return dois, omids


def outcome(index, cited_doi, cited_omid):
    if index is None:
        return 'api_error'
    dois, omids = index
    if not dois and not omids:
        return 'citing_work_absent'
    if (cited_doi or '').lower() in dois or (omid(cited_omid) and omid(cited_omid) in omids):
        return 'present'
    return 'citing_work_without_it'


def check():
    token = os.environ.get('OC_TOKEN')
    rows = list(csv.DictReader(open(INPUT, encoding='utf-8')))
    citing = sorted({r['citing_work_doi'] for r in rows})
    print(f'{len(rows)} matches, {len(citing)} citing works', flush=True)
    cache = {}
    for c in citing:
        t = time.time()
        cache[c] = cited(c, token)
        time.sleep(max(0, 0.4 - (time.time() - t)))      # at most 150 requests a minute
    with open(OUTPUT, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, COLS + ['outcome'])
        w.writeheader()
        for r in rows:
            r['outcome'] = outcome(cache[r['citing_work_doi']], r['cited_doi'], r['cited_omid'])
            w.writerow(r)
    summary()


def summary():
    rows = list(csv.DictReader(open(OUTPUT, encoding='utf-8')))
    c = Counter((r['judgement'], r['outcome']) for r in rows)
    print(f"{'judgement':<28}" + ''.join(f'{o:>24}' for o in OUTCOMES))
    for j in sorted({r['judgement'] for r in rows}):
        print(f'{j:<28}' + ''.join(f'{c[j, o]:>24}' for o in OUTCOMES))
    right = [r for r in rows if r['judgement'] != 'wrong']
    present = sum(r['outcome'] == 'present' for r in right)
    print(f'\nright matches already in the Index: {present}/{len(right)} ({100 * present / len(right):.1f}%); '
          f'right and new: {len(right) - present}/{len(rows)} ({100 * (len(right) - present) / len(rows):.1f}% of the matches)')


if __name__ == '__main__':
    {'build': build, 'check': check, 'summary': summary}.get(sys.argv[1] if len(sys.argv) > 1 else '',
                                                              lambda: sys.exit(__doc__))()
