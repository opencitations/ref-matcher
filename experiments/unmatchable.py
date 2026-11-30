"""How many references without a DOI have no content a matcher could use? (read only)

    python unmatchable.py <dump batches folder>     (needs duckdb; the folder written by script/batch/prepare_dump.py)

Over every batch of the dump (one distinct reference per row, with the list of its occurrences), counted by
occurrences and by distinct references:
    empty          no field and no unstructured string
    year only      the year and nothing else
    unmatchable    no author, no title (article or volume), no unstructured string and no DOI: with year,
                   volume and page a candidate reaches at most 12 points (1 + 3 + 8), below every threshold
                   considered (the lowest, 16, accepts from 14.4)
Then the 15 most repeated references of the dump. The paper's figures are in results/unmatchable.txt.
"""
import sys
import time

import duckdb

FIELDS = ('year', 'volume', 'first_page', 'first_author_lastname', 'article_title', 'volume_title',
          'journal_title', 'doi', 'unstructured')


def empty(c):
    return f"coalesce(trim({c}), '') = ''"


def main(folder):
    src = f"read_parquet('{folder}/*/*.parquet')"
    con = duckdb.connect()
    for s in ('threads=4', "memory_limit='8GB'"):
        con.execute(f'SET {s}')
    occ = next(c for c, t, *_ in con.execute(f'DESCRIBE SELECT * FROM {src}').fetchall() if t.endswith('[]'))
    groups = {'empty': ' AND '.join(empty(c) for c in FIELDS),
              'year only': f"NOT {empty('year')} AND " + ' AND '.join(empty(c) for c in FIELDS if c != 'year'),
              'unmatchable': ' AND '.join(empty(c) for c in ('first_author_lastname', 'article_title',
                                                               'volume_title', 'unstructured', 'doi'))}
    t = time.time()
    sel = ', '.join(f'count(*) FILTER (WHERE {w}), sum(len({occ})) FILTER (WHERE {w})' for w in groups.values())
    r = con.execute(f'SELECT count(*), sum(len({occ})), {sel} FROM {src}').fetchone()
    d, o = r[0], r[1]
    print(f'{d:,} distinct references, {o:,} occurrences, {time.time() - t:.0f} s\n')
    print(f"{'group':<14}{'distinct':>14}{'%':>8}{'occurrences':>16}{'%':>8}")
    for i, name in enumerate(groups):
        nd, no = r[2 + 2 * i] or 0, r[3 + 2 * i] or 0
        print(f'{name:<14}{nd:>14,}{100 * nd / d:>7.2f}%{no:>16,}{100 * no / o:>7.2f}%')
    print('\nThe 15 most repeated references (occurrences | year | author | title | volume title | journal | text):')
    for n, *c in con.execute(f"""SELECT len({occ}) AS n, year, first_author_lastname, article_title, volume_title,
                                       journal_title, left(unstructured, 70) FROM {src} ORDER BY n DESC LIMIT 15""").fetchall():
        print(f'  {n:>11,} | ' + ' | '.join(str(x or '')[:50] for x in c))


if __name__ == '__main__':
    main(sys.argv[1]) if len(sys.argv) == 2 else sys.exit(__doc__)
