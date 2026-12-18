"""The random sample of 2,000 references without a DOI from the whole June 2026 Crossref dump.

    python random_sample.py draw <no_doi_references.jsonl> <out_dir> [N=2000]
        draws N references and writes them as Crossref-like files of 100 references each
        (sample_0000.json, ...), which the tool and match_bulk.py read as any Crossref file
    python random_sample.py citing <no_doi_references.jsonl> <sample_dir> <out.csv>
        draws the sample again and writes, for each reference, the work that cites it (the sample files keep only
        the reference); stops if the references drawn differ from those in <sample_dir>

no_doi_references.jsonl is written by script/bulk_doi.py: one reference without a structured DOI per line, with
its citing work ({"citing_work", "citing_work_doi", "reference"}); for the June 2026 dump it is 239 GB.

Sampling: to avoid reading the whole file, a random byte position is drawn and the line containing it is taken.
A long line would be taken more often than a short one, so each line found is accepted with probability
L_MIN / its length, which makes the sample uniform over the lines (the references). The seed is fixed (7, or the
environment variable SEED): the same file gives the same sample. results/random_sample/ holds the sample of the
paper (drawn on 8 October 2026); results/random_sample_2/ the second one (SEED=8), drawn to test the rules of rules.py.
"""
import csv
import glob
import json
import os
import random
import sys

L_MIN, PER_FILE = 120, 100
SEED = int(os.environ.get('SEED', 7))     # 7: the paper's sample; 8: the second sample (rules.py)


def draw(src, n):
    """The first n lines drawn, as parsed JSON, in drawing order."""
    size = os.path.getsize(src)
    rng = random.Random(SEED)
    taken, seen = [], set()
    with open(src, 'rb') as f:
        while len(taken) < n:
            p = rng.randrange(size)                     # the line containing a random byte
            a = max(0, p - 65536)
            f.seek(a)
            before = f.read(p - a)
            k = before.rfind(b'\n')
            if k < 0 and a > 0:
                continue                                # line longer than 64 KB: skipped
            pos = a + k + 1
            f.seek(pos)
            line = f.readline()
            if not line.strip() or pos in seen or rng.random() > L_MIN / len(line):
                continue
            seen.add(pos)
            taken.append(json.loads(line))
    return taken


def write_sample(src, out, n=2000):
    refs = [d['reference'] for d in draw(src, n)]
    os.makedirs(out, exist_ok=True)
    for k in range(0, n, PER_FILE):
        name = f'sample_{k // PER_FILE:04d}'
        with open(os.path.join(out, name + '.json'), 'w', encoding='utf-8') as g:
            json.dump({'message': {'DOI': f'sample/{k // PER_FILE:04d}', 'reference-count': len(refs[k:k + PER_FILE]),
                                   'reference': refs[k:k + PER_FILE]}}, g, ensure_ascii=False)
    print(f'{len(refs)} references in {(n + PER_FILE - 1) // PER_FILE} files in {out}')


def write_citing(src, sample_dir, out):
    expected = [r for p in sorted(glob.glob(os.path.join(sample_dir, 'sample_*.json')))
                for r in json.load(open(p, encoding='utf-8'))['message']['reference']]
    drawn = draw(src, len(expected))
    different = sum(d['reference'] != e for d, e in zip(drawn, expected))
    if different:
        sys.exit(f'{different} references differ from {sample_dir}: the file has changed')
    with open(out, 'w', newline='', encoding='utf-8') as g:
        w = csv.writer(g)
        w.writerow(['file', 'reference_id', 'citing_work', 'citing_work_doi'])
        for i, d in enumerate(drawn):
            w.writerow([f'sample_{i // PER_FILE:04d}', f'ref_{i % PER_FILE + 1}', d.get('citing_work'),
                        d.get('citing_work_doi')])
    print(f'{len(drawn)} references identical to {sample_dir}; citing works in {out}')


if __name__ == '__main__':
    if sys.argv[1:2] == ['draw'] and len(sys.argv) >= 4:
        write_sample(sys.argv[2], sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else 2000)
    elif sys.argv[1:2] == ['citing'] and len(sys.argv) == 5:
        write_citing(*sys.argv[2:5])
    else:
        sys.exit(__doc__)
