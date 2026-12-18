"""Shared paths and helpers for the experiments of the paper (see README.md)."""
import glob
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
RESULTS = os.path.join(HERE, 'results')
DATASET = os.environ.get('DATASET', os.path.join(REPO, 'data', 'crossref_dataset'))
GROBID_CONFIG = os.environ.get('GROBID_CONFIG', os.path.join(REPO, 'data', 'grobid', 'config.json'))
# references without a structured DOI in the June 2026 Crossref dump
POPULATION = int(os.environ.get('POPULATION', 779_472_572))
THRESHOLDS = (26, 24, 22, 20, 18, 16)
PASSES = ('original', 'grobid', 'no_year')      # the tool's passes, in order
ADJUSTMENT = 0.9                                 # a candidate is accepted from 0.9 x threshold


def tool():
    """The ReferenceMatchingTool module of this repository."""
    sys.path[:0] = [os.path.join(REPO, 'script'), REPO]
    import logging
    logging.disable(logging.CRITICAL)
    import ReferenceMatchingTool
    return ReferenceMatchingTool


def read_jsonl(path):
    if not os.path.exists(path):
        return []
    with open(path, encoding='utf-8') as f:
        return [json.loads(line) for line in f]


def results(name, suffix=os.environ.get('SUFFIX', '')):
    """Path of results/<name>_results<SUFFIX>.jsonl."""
    return os.path.join(RESULTS, f'{name}_results{suffix}.jsonl')


def references(dataset=DATASET):
    """(id, Crossref reference) for every reference of the Crossref dataset; id = <file>/ref_<n>, n from 1."""
    for p in sorted(glob.glob(os.path.join(dataset, '*.json'))):
        base = os.path.splitext(os.path.basename(p))[0]
        with open(p, encoding='utf-8') as f:
            refs = json.load(f)['message'].get('reference') or []
        for i, ref in enumerate(refs, 1):
            yield f'{base}/ref_{i}', ref


def doi_norm(value):
    return (value or '').strip().lower().removeprefix('https://doi.org/').removeprefix('doi:')


def accepted(record, threshold):
    """(accepted, br) at `threshold` for a record of paper_runs.py: a reference run at threshold 26 keeps
    its match; a reference run without acceptance (threshold 1000) is accepted by the first pass whose
    best candidate scores at least 0.9 x threshold, as the tool's adaptive adjustment does."""
    if record.get('accepted'):
        return True, record.get('br')
    for p in PASSES:
        c = (record.get('candidates') or {}).get(p)
        if c and c['score'] >= ADJUSTMENT * threshold:
            return True, c['br']
    return False, None


def best(record):
    """(pass, candidate) with the highest score over the passes, or (None, None)."""
    cands = [(p, c) for p, c in (record.get('candidates') or {}).items() if c and c['score']]
    return max(cands, key=lambda x: x[1]['score']) if cands else (None, None)


def wilson(k, n, z=1.96):
    """Proportion k/n with its 95% Wilson interval, as text."""
    if not n:
        return 'n/a'
    p = k / n
    d = 1 + z * z / n
    m = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return f'{100 * p:.1f}% [{100 * (m - h):.1f}-{100 * (m + h):.1f}]'
