"""Section 4.3: the references without a DOI not matched at the default threshold, by whether a query could be
formulated with the Crossref fields alone or only with the fields extracted by GROBID.

    python failures_grobid.py

A query can be formulated with first author and title, or with year and two of first author, volume and page
(the queries of Table 1 without a DOI). In the paper: of the 226 references without a DOI whose queries return no
candidate (Table 5), 165 could be queried only thanks to GROBID.
"""
import json
from collections import Counter

from common import accepted, best, read_jsonl, results


def queryable(fields):
    f = fields or {}
    author, year, volume, page = (bool(f.get(k)) for k in ('first_author_lastname', 'year', 'volume', 'first_page'))
    title = bool(f.get('article_title'))
    return (author and title) or (year and author and page) or (year and volume and page) or (year and author and volume)


count = Counter()
for r in read_jsonl(results('dataset')):
    if r.get('has_doi') or accepted(r, 26)[0]:
        continue
    _, candidate = best(r)
    if not r.get('queries_run'):
        group = 'no query can be formulated (including the references that are not bibliographic)'
    elif not candidate:
        group = 'queries run, no candidate'
    else:
        group = 'candidate below the threshold'
    how = ('queryable with the Crossref fields' if queryable(r['ref']) else
           'queryable only with the fields extracted by GROBID' if queryable(r.get('ref_grobid')) else 'not queryable')
    count[group, how] += 1
for (group, how), n in sorted(count.items()):
    print(f'{group:<85} {how:<52} {n:>4}')
print('\nqueries run, no candidate, queryable only thanks to GROBID:',
      count['queries run, no candidate', 'queryable only with the fields extracted by GROBID'])
