"""Tables 5-8 of the paper, and the breakdown of the rejected candidates, from the results of paper_runs.py.

    python tables.py                      -> results/tables<SUFFIX>.txt (also printed)

Environment: SUFFIX (as in paper_runs.py), POPULATION (references without a DOI to project on; default
779,472,572, June 2026 Crossref dump), ENDPOINT (the Meta SPARQL endpoint used by the runs: needed only by
Table 5, to tell DOIs absent from Meta), SKIP_META=1 (no query: Table 5 then has no "absent from Meta" row).

A reference run without acceptance (threshold 1000) is accepted at threshold t by the first pass whose best
candidate scores at least 0.9 x t (common.accepted), so a single run gives every threshold.
"""
import json
import os
import random
import re
import urllib.parse
import urllib.request
from collections import Counter, defaultdict

from common import (POPULATION, RESULTS, THRESHOLDS, accepted, best, read_jsonl, references, results,
                    tool)

SUFFIX = os.environ.get('SUFFIX', '')
ENDPOINT = os.environ.get('ENDPOINT', 'https://sparql.opencitations.net/meta')

lines = []


def say(s=''):
    lines.append(s)
    print(s)


def table_heldout(title, records):
    """Table 7: precision and recall by threshold; returns {threshold: precision}."""
    prec = {}
    say(f'TABLE 7 - held-out: {len(records)} references {title}, DOI hidden')
    say(f"{'threshold':>9}{'accepted':>10}{'correct':>9}{'wrong':>7}{'recall':>9}{'precision':>11}")
    for t in THRESHOLDS:
        acc = [(r, br) for r in records for ok, br in [accepted(r, t)] if ok]
        ok = sum(br in r['truth'] for r, br in acc)
        prec[t] = ok / len(acc) if acc else 0
        say(f'{t:>9}{len(acc):>10}{ok:>9}{len(acc) - ok:>7}{100 * ok / len(records):>8.1f}%{100 * prec[t]:>10.1f}%')
    say()
    return prec


def table_heldout_early_stop(records):
    """Table 7, the tool as it runs (stop at the first candidate reaching the threshold), from the
    heldout_tool<t> runs of paper_runs.py, where they exist."""
    truth = {r['id']: r['truth'] for r in records}
    rows = []
    for t in THRESHOLDS:
        run = [r for r in read_jsonl(results(f'heldout_tool{t}', SUFFIX)) if r['id'] in truth]
        if run:
            acc = [r for r in run if r.get('br')]
            ok = sum(r['br'] in truth[r['id']] for r in acc)
            rows.append(f'{t:>9}{len(acc):>10}{ok:>9}{len(acc) - ok:>7}{100 * ok / len(run):>8.1f}%'
                        f'{100 * ok / max(len(acc), 1):>10.1f}%')
    if rows:
        say(f'TABLE 7 - the same references with the tool as it runs (early stop at the first candidate)')
        say(f"{'threshold':>9}{'accepted':>10}{'correct':>9}{'wrong':>7}{'recall':>9}{'precision':>11}")
        for row in rows:
            say(row)
        say()


dataset = read_jsonl(results('dataset', SUFFIX))
target = [r for r in dataset if not r.get('has_doi')]          # the references without a DOI

# ---------------------------------------------------------------------------------- Table 7, held-out
prec = {}
heldout = read_jsonl(results('heldout', SUFFIX))
if heldout:
    crossref = [r for r in heldout if r.get('doi_asserted_by') == 'crossref']
    prec = table_heldout('with a DOI inferred by Crossref', crossref)
    table_heldout_early_stop(crossref)
    table_heldout('with a DOI deposited by the publisher (control)',
                  [r for r in heldout if r.get('doi_asserted_by') != 'crossref'])

# ------------------------------------------------- Table 8, identification rate and projection
if target:
    by_pub = defaultdict(list)
    for r in target:
        by_pub[r['id'].split('/')[0]].append(r)
    pubs = list(by_pub.values())
    random.seed(7)
    say(f'TABLE 8 - {len(target)} references without a DOI, bootstrap over {len(pubs)} publications '
        f'(10,000 resamples); projection on {POPULATION:,} references')
    say(f"{'threshold':>9}{'rate (95% CI)':>24}{'projection (95% CI)':>26}{'precision':>11}{'correct links':>15}")
    for t in THRESHOLDS:
        rate = sum(accepted(r, t)[0] for r in target) / len(target)
        v = []
        for _ in range(10000):
            sample = [pubs[random.randrange(len(pubs))] for _ in pubs]
            v.append(sum(accepted(r, t)[0] for p in sample for r in p) / sum(len(p) for p in sample))
        v.sort()
        lo, hi = v[250], v[9750]
        p = prec.get(t, float('nan'))
        say(f'{t:>9}{100 * rate:>8.1f}% [{100 * lo:.1f}-{100 * hi:.1f}]'
            f'{POPULATION * rate / 1e6:>12.0f}M [{POPULATION * lo / 1e6:.0f}-{POPULATION * hi / 1e6:.0f}]'
            f'{100 * p:>10.1f}%{POPULATION * rate * p / 1e6:>13.0f}M')
    say()

# ---------------------------------------------------------- Table 6, type of cited work
WEB = re.compile(r'https?://|www\.', re.I)
CONF = re.compile(r'proceedings|conference|symposium|workshop|congress|proc\.', re.I)
BOOK = re.compile(r'\bin:|\beds?\.|\(eds?\)|editor|press\b|publisher|verlag|edition|\bpp\.\s*\d', re.I)
GREY = re.compile(r'report|thesis|dissertation|directive|regulation|standard\b|\biso\b|guideline|'
                  r'working paper|technical note|white paper|agency|ministry|commission', re.I)
DATA = dict(references())


def work_type(ref):
    """Heuristic type of the cited work, from the fields and cues in the unstructured string."""
    t = ' '.join(str(ref.get(k) or '') for k in ('unstructured', 'article-title', 'volume-title',
                                                  'series-title', 'journal-title'))
    if WEB.search(t) and not (ref.get('journal-title') or ref.get('article-title')):
        return 'Web page'
    if CONF.search(t):
        return 'Conference proceedings'
    if GREY.search(t):
        return 'Report, thesis or regulatory document'
    if ref.get('journal-title') or (ref.get('volume') and ref.get('first-page')):
        return 'Journal article'
    if ref.get('volume-title') or ref.get('series-title') or ref.get('ISBN') or BOOK.search(t):
        return 'Book or book chapter'
    return 'Not classifiable'


if target:
    g = defaultdict(lambda: [0, 0, 0])
    for r in target:
        k = work_type(DATA[r['id']])
        g[k][0] += 1
        g[k][1] += accepted(r, 26)[0]
        g[k][2] += accepted(r, 24)[0]
    say('TABLE 6 - identification rate on references without a DOI, by type of cited work')
    say(f"{'type':<40}{'n':>5}{'share':>8}{'t=26':>8}{'t=24':>8}")
    for k in sorted(g, key=lambda k: -g[k][0]):
        n, a, b = g[k]
        say(f'{k:<40}{n:>5}{100 * n / len(target):>7.1f}%{100 * a / n:>7.1f}%{100 * b / n:>7.1f}%')
    say()

# ---------------------------------------------------------------------- Table 5, failures
URL_ONLY = re.compile(r'^\W*(https?://\S+|www\.\S+)\W*(accessed|retrieved|last access)?[^a-z]*$', re.I)


def absent_dois(dois):
    """The DOIs that the Meta of ENDPOINT does not have (the same Meta as the runs)."""
    if os.environ.get('SKIP_META'):
        return set()
    xs = '<http://www.w3.org/2001/XMLSchema#string>'
    found = set()
    for i in range(0, len(dois), 500):
        vals = ' '.join('"%s"^^%s' % (d.replace('\\', '\\\\').replace('"', '\\"'), xs) for d in dois[i:i + 500])
        q = ('PREFIX datacite: <http://purl.org/spar/datacite/>\n'
             'PREFIX literal: <http://www.essepuntato.it/2010/06/literalreification/>\n'
             f'SELECT DISTINCT ?doi WHERE {{ VALUES ?doi {{ {vals} }} '
             '?id datacite:usesIdentifierScheme datacite:doi ; literal:hasLiteralValue ?doi . }')
        req = urllib.request.Request(ENDPOINT, data=urllib.parse.urlencode({'query': q}).encode(),
                                     headers={'Accept': 'application/sparql-results+json'})
        for b in json.load(urllib.request.urlopen(req, timeout=300))['results']['bindings']:
            found.add(b['doi']['value'])
    return set(dois) - found


if dataset and len(dataset) >= 4400:
    unmatched = [r for r in dataset if not accepted(r, 26)[0]]
    absent = absent_dois(sorted({r['doi'] for r in unmatched if r.get('has_doi')}))
    cat = Counter()
    for r in unmatched:
        group = 'DOI' if r.get('has_doi') else 'no DOI'
        _, c = best(r)
        text = (DATA[r['id']].get('unstructured') or '').strip()
        if r.get('has_doi') and r['doi'] in absent:
            k = 'cited work absent from Meta'
        elif not r.get('has_doi') and text and URL_ONLY.match(text):
            k = 'not bibliographic (URL)'
        elif not r.get('queries_run'):
            k = 'no query can be formulated'
        elif not c:
            k = 'queries run, no candidate'
        elif c['score'] == 22:
            k = 'below threshold, exactly 22 points'
        else:
            k = 'below threshold, other scores'
        cat[(group, k)] += 1
    nd = sum(v for (g, _), v in cat.items() if g == 'DOI')
    nn = len(unmatched) - nd
    say(f'TABLE 5 - typology of the {len(unmatched)} references not matched at threshold 26 '
        f'(with DOI {nd}, without DOI {nn})' + (' [SKIP_META: absence from Meta not checked]'
                                                if os.environ.get('SKIP_META') else ''))
    for k in ('no query can be formulated', 'queries run, no candidate', 'below threshold, exactly 22 points',
              'below threshold, other scores', 'cited work absent from Meta', 'not bibliographic (URL)'):
        a, b = cat[('DOI', k)], cat[('no DOI', k)]
        say(f'{k:<40}{a:>6} ({100 * a / max(nd, 1):4.1f}%){b:>6} ({100 * b / max(nn, 1):4.1f}%)')
    say()

    # ------------------------------------- breakdown of the rejected candidates without a DOI
    T = tool()
    M = T.OpenCitationsMatcherThreadSafe()

    def points(fields, cand, field):
        ref = T.Reference(**{field: fields.get(field) or ''})
        return M.calculate_matching_score(ref, {k: {'value': v} for k, v in cand['fields'].items()})

    below = [(r, *best(r)) for r in target if not accepted(r, 26)[0]]
    below = [(r, p, c) for r, p, c in below if c]
    d, years = Counter(), Counter()
    for r, p, c in below:
        fields = dict(r.get('ref_grobid') or r['ref']) if p in ('grobid', 'no_year') and r.get('ref_grobid') \
            else dict(r['ref'])
        if p == 'no_year':
            fields['year'] = ''
        title = points(fields, c, 'article_title')
        d['title 13-14'] += title >= 13
        d['title 10-12'] += 10 <= title < 13
        d['title 0'] += title == 0
        d['author +7'] += points(fields, c, 'first_author_lastname') > 0
        d['author in the reference but 0 points'] += bool(fields.get('first_author_lastname')) and \
            'author_name' in c['fields'] and points(fields, c, 'first_author_lastname') == 0
        d['page +8'] += points(fields, c, 'first_page') > 0
        d['volume +3'] += points(fields, c, 'volume') > 0
        try:
            dy = abs(int(str(fields.get('year'))[:4]) - int(str(c['fields'].get('pub_date'))[:4]))
            years[dy if dy < 3 else '3+'] += 1
        except ValueError:
            years['n/a'] += 1
    say(f'BREAKDOWN - {len(below)} references without a DOI with a candidate below threshold 26')
    for k, v in d.items():
        say(f'  {k:<40}{v:>5} ({100 * v / len(below):.0f}%)')
    say(f'  year difference (reference vs candidate): {dict(years)}')

with open(os.path.join(RESULTS, f'tables{SUFFIX}.txt'), 'w', encoding='utf-8') as f:
    f.write('\n'.join(lines) + '\n')
