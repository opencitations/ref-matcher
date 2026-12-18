"""The runs of the tool behind Tables 5-8 of the paper, on the Crossref dataset (data/crossref_dataset).

    python paper_runs.py dataset          every reference of the 100 files (4,480): with a DOI at threshold 26,
                                          without one at threshold 1000 (never accept: every pass, best candidate)
    python paper_runs.py heldout          every reference with a DOI whose work is in Meta, one per DOI, DOI
                                          hidden, threshold 1000; 'doi_asserted_by' separates the DOIs inferred
                                          by Crossref (Table 7) from those deposited by the publisher (control)
    python paper_runs.py heldout_tool     the DOI-inferred-by-Crossref references of the held-out with the tool as
                                          it runs (THRESHOLD, default 26; stop at the first candidate reaching it)
    python paper_runs.py rerun <mode>     runs again, with the same code, the references of <mode> whose queries
                                          ran but returned nothing (a failed query on the endpoint)

Each reference is written as soon as it is done to results/<mode>_results<SUFFIX>.jsonl (heldout_tool:
heldout_tool<THRESHOLD>_results<SUFFIX>.jsonl): a run that stops resumes from the missing ones.

Environment: ENDPOINT (Meta SPARQL endpoint; the paper used a local QLever with Meta 9.3.0,
https://doi.org/10.5281/zenodo.23063958), GROBID_CONFIG (default data/grobid/config.json; GROBID 0.9.1),
DATASET, PARALLEL (references in parallel, default the tool's), RATE (requests per second, default the
tool's), SUFFIX, THRESHOLD, LIMIT (only the first N references, for tests).

How one run gives every threshold: a reference without acceptance (threshold 1000) goes through every pass
(original metadata, GROBID, without the year) and the tool returns the best candidate of each pass. At
threshold t the tool accepts the first pass whose score is at least 0.9 x t (adaptive adjustment, the same in
every pass): tables.py applies this rule (common.accepted).
"""
import asyncio
import json
import os
import random
import sys
import time

from common import DATASET, GROBID_CONFIG, doi_norm, read_jsonl, references, results, tool

T = tool()
ENDPOINT = os.environ.get('ENDPOINT', T.DEFAULT_SPARQL_ENDPOINT)
SUFFIX = os.environ.get('SUFFIX', '')
THRESHOLD = int(os.environ.get('THRESHOLD', 26))
NO_ACCEPT = 1000
FIELDS = ('year', 'first_author_lastname', 'article_title', 'volume', 'first_page', 'doi')


def processor():
    """ReferenceProcessor and matcher arguments. skip_unreachable is off: at threshold 1000 every candidate
    of every pass is needed."""
    cfg = T.MatcherConfig()
    cfg.max_concurrent_references = int(os.environ.get('PARALLEL', cfg.max_concurrent_references))
    cfg.requests_per_second = float(os.environ.get('RATE', cfg.requests_per_second))
    cfg.skip_unreachable = False
    P = T.ReferenceProcessor(use_grobid=True, grobid_config=GROBID_CONFIG, endpoint=ENDPOINT, config=cfg)
    assert P.use_grobid, f'GROBID not reachable ({GROBID_CONFIG}): start it first'
    print(f'endpoint {ENDPOINT} | GROBID {GROBID_CONFIG} | {cfg.max_concurrent_references} in parallel, '
          f'{cfg.requests_per_second} req/s | dataset {DATASET}', flush=True)
    return P, dict(endpoint=ENDPOINT, config=cfg, query_cache=P.query_cache, rate_limiter=P.rate_limiter)


def build(P, ref, hide_doi=False):
    """The same Reference the tool builds in _process_crossref_file."""
    year = P._extract_year_from_data(ref)
    return T.Reference(year=str(year) if year else '', first_author_lastname=P._extract_author(ref),
                       article_title=P._extract_title(ref), volume=ref.get('volume', ''),
                       first_page=P._extract_page(ref), doi='' if hide_doi else ref.get('DOI', ''),
                       unstructured=ref.get('unstructured', ''))


def compact(res):
    """The tool's result reduced to what the tables need."""
    if res is None:
        return {'error': True}
    if not res.get('below_threshold'):
        return {'accepted': True, 'score': res.get('score'), 'query_type': res.get('query_type'),
                'br': res.get('br', {}).get('value'), 'queries_failed': res.get('queries_failed', 0),
                'fields': {k: v['value'] for k, v in res.items() if isinstance(v, dict) and 'value' in v}}
    out = {k: res.get(k) for k in ('score_original', 'score_grobid', 'score_no_year', 'grobid_attempted',
                                   'grobid_fields', 'queries_run', 'queries_failed')}
    out['candidates'] = {}
    for p, b in (res.get('best_candidates') or {}).items():
        if b:
            out['candidates'][p] = {'score': b.get('score'), 'query_type': b.get('query_type'),
                                    'br': b.get('br', {}).get('value'),
                                    'fields': {k: v['value'] for k, v in b.items() if isinstance(v, dict) and 'value' in v}}
    return out


def reference_fields(P, ref, with_grobid=False):
    """The fields the tool compared with the candidates: normalized, and for the GROBID pass after the merge
    with GROBID's fields (the tool's own function). Saved so that scores can be recomputed later."""
    r = T.normalize_reference_safe(T.Reference(**ref.__dict__))
    if with_grobid:
        g = P.grobid_processor.process_unstructured_reference(r.unstructured)
        if g:
            P._merge_reference_data(r, g, True)
    return {k: getattr(r, k) for k in FIELDS}


async def heldout_truth(M, dois):
    """DOI -> its works in Meta (the right answer of the held-out)."""
    xs = '<http://www.w3.org/2001/XMLSchema#string>'
    truth = {}
    for i in range(0, len(dois), 500):
        vals = ' '.join(f'"{T.OpenCitationsMatcherThreadSafe._esc(d)}"^^{xs}' for d in dois[i:i + 500])
        q = ('PREFIX datacite: <http://purl.org/spar/datacite/>\n'
             'PREFIX literal: <http://www.essepuntato.it/2010/06/literalreification/>\n'
             f'SELECT DISTINCT ?doi ?br WHERE {{ VALUES ?doi {{ {vals} }}\n'
             '  ?id datacite:usesIdentifierScheme datacite:doi ; literal:hasLiteralValue ?doi .\n'
             '  ?br datacite:hasIdentifier ?id . }')
        for b in await M._execute_query(q, 'heldout_truth'):
            truth.setdefault(b['doi']['value'], []).append(b['br']['value'])
    return truth


async def heldout_jobs(M, done):
    """Every reference with a DOI, one per DOI, whose work is in Meta. First those whose DOI was inferred by
    Crossref, shuffled with seed 7 (the order of the paper's first 400-reference held-out, which is
    therefore a subset), then those deposited by the publisher."""
    cr = [(rid, ref) for rid, ref in references()
          if ref.get('doi-asserted-by') == 'crossref' and doi_norm(ref.get('DOI'))]
    random.seed(7)
    random.shuffle(cr)
    pub = [(rid, ref) for rid, ref in references()
           if ref.get('doi-asserted-by') != 'crossref' and doi_norm(ref.get('DOI')).startswith('10.')]
    random.shuffle(pub)
    chosen, seen = [], set()
    for rid, ref in cr + pub:
        if doi_norm(ref['DOI']) not in seen:
            seen.add(doi_norm(ref['DOI']))
            chosen.append((rid, ref))
    truth = await heldout_truth(M, [doi_norm(ref['DOI']) for _, ref in chosen])
    sample = [(rid, ref) for rid, ref in chosen if doi_norm(ref['DOI']) in truth]
    print(f'held-out: {len(sample)} references with a known answer out of {len(chosen)} distinct DOIs '
          f'({sum(ref.get("doi-asserted-by") == "crossref" for _, ref in sample)} inferred by Crossref)', flush=True)
    return [(rid, ref, NO_ACCEPT, {'hidden_doi': doi_norm(ref['DOI']), 'truth': truth[doi_norm(ref['DOI'])],
                                   'doi_asserted_by': ref.get('doi-asserted-by')})
            for rid, ref in sample if rid not in done]


async def main(mode):
    out_path = results(mode, SUFFIX)
    done = {r['id'] for r in read_jsonl(out_path)}
    P, options = processor()
    async with T.OpenCitationsMatcherThreadSafe(**options) as M:
        if mode == 'dataset':
            jobs = []
            for rid, ref in references():
                if rid not in done:
                    has_doi = doi_norm(ref.get('DOI')).startswith('10.')
                    jobs.append((rid, ref, 26 if has_doi else NO_ACCEPT,
                                 {'has_doi': has_doi, 'doi': doi_norm(ref.get('DOI')),
                                  'doi_asserted_by': ref.get('doi-asserted-by')}))
        else:
            jobs = await heldout_jobs(M, done)
        if os.environ.get('LIMIT'):
            jobs = jobs[:int(os.environ['LIMIT'])]
        print(f'{mode}: {len(jobs)} references to run ({len(done)} already done) -> {out_path}', flush=True)
        sem, lock = asyncio.Semaphore(P.matcher_config.max_concurrent_references), asyncio.Lock()
        t0, n = time.time(), 0
        with open(out_path, 'a', encoding='utf-8') as out:
            async def one(rid, ref, threshold, extra):
                nonlocal n
                async with sem:
                    t = time.time()
                    r = build(P, ref, hide_doi='hidden_doi' in extra)
                    res = await P.process_reference(r, M, threshold=threshold, use_doi=True)
                    rec = {'id': rid, 'run_threshold': threshold, 'seconds': round(time.time() - t, 1),
                           **extra, **compact(res)}
                    if not rec.get('accepted'):
                        rec['ref'] = reference_fields(P, r)
                        if res and res.get('grobid_attempted'):
                            rec['ref_grobid'] = reference_fields(P, r, with_grobid=True)
                async with lock:
                    out.write(json.dumps(rec, ensure_ascii=False) + '\n')
                    out.flush()
                    n += 1
                    if n % 25 == 0:
                        print(f'  {n}/{len(jobs)} | {time.time() - t0:.0f} s', flush=True)
            await asyncio.gather(*(one(*j) for j in jobs))
    print(f'{mode}: done in {time.time() - t0:.0f} s', flush=True)


async def heldout_tool():
    """The held-out references with the tool as it runs: fixed threshold, stop at the first candidate reaching
    it, skip_unreachable on (same results, faster). Compared with Table 7, this shows what stopping at the first
    candidate costs instead of keeping the best one."""
    out_path = results(f'heldout_tool{THRESHOLD}', SUFFIX)
    done = {r['id'] for r in read_jsonl(out_path)}
    data = dict(references())
    jobs = [r for r in read_jsonl(results('heldout', SUFFIX))
            if r.get('doi_asserted_by') == 'crossref' and r['id'] not in done]
    P, options = processor()
    P.matcher_config.skip_unreachable = True
    print(f'threshold {THRESHOLD}: {len(jobs)} to run ({len(done)} already done) -> {out_path}', flush=True)
    sem, t0, n = asyncio.Semaphore(P.matcher_config.max_concurrent_references), time.time(), 0
    async with T.OpenCitationsMatcherThreadSafe(**options) as M:
        with open(out_path, 'a', encoding='utf-8') as out:
            async def one(v):
                nonlocal n
                async with sem:
                    res = await P.process_reference(build(P, data[v['id']], hide_doi=True), M,
                                                    threshold=THRESHOLD, use_doi=True)
                ok = res and not res.get('below_threshold')
                out.write(json.dumps({'id': v['id'], 'br': res['br']['value'] if ok else None,
                                      'score': res.get('score') if ok else None,
                                      'query_type': res.get('query_type') if ok else None,
                                      'queries_failed': (res or {}).get('queries_failed', 0)}) + '\n')
                out.flush()
                n += 1
                if n % 50 == 0:
                    print(f'  {n}/{len(jobs)} | {time.time() - t0:.0f} s', flush=True)
            await asyncio.gather(*(one(v) for v in jobs))


def suspicious(rec):
    """Lost queries (queries_failed), or queries run but no candidate at all: either nothing was there or a
    query failed on the endpoint."""
    return bool(rec.get('queries_failed')) or (
        not rec.get('accepted') and rec.get('queries_run')
        and not any(c and c.get('score') for c in (rec.get('candidates') or {}).values()))


async def rerun(mode):
    """Runs the suspicious references of <mode> again with the same code and parameters, and replaces their
    result in the file."""
    path = results(mode, SUFFIX)
    recs = read_jsonl(path)
    todo = {r['id']: r for r in recs if suspicious(r)}
    print(f'{mode}: {len(todo)} references to run again', flush=True)
    P, options = processor()
    data = {rid: ref for rid, ref in references() if rid in todo}
    new = {}
    async with T.OpenCitationsMatcherThreadSafe(**options) as M:
        sem = asyncio.Semaphore(P.matcher_config.max_concurrent_references)

        async def one(rid, old):
            async with sem:
                r = build(P, data[rid], hide_doi=mode == 'heldout')
                t = time.time()
                res = await P.process_reference(r, M, threshold=old['run_threshold'], use_doi=True)
                extra = {k: old[k] for k in ('has_doi', 'doi', 'doi_asserted_by', 'hidden_doi', 'truth') if k in old}
                rec = {'id': rid, 'run_threshold': old['run_threshold'], 'seconds': round(time.time() - t, 1),
                       'reprocessed': True, **extra, **compact(res)}
                if not rec.get('accepted'):
                    rec['ref'] = reference_fields(P, r)
                    if res and res.get('grobid_attempted'):
                        rec['ref_grobid'] = reference_fields(P, r, with_grobid=True)
                new[rid] = rec
        await asyncio.gather(*(one(rid, r) for rid, r in todo.items()))
    recovered = sum(not suspicious(r) for r in new.values())
    with open(path + '.tmp', 'w', encoding='utf-8') as out:
        for r in recs:
            out.write(json.dumps(new.get(r['id'], r), ensure_ascii=False) + '\n')
    os.replace(path + '.tmp', path)
    print(f'{mode}: {recovered} of {len(new)} now have a candidate or a match', flush=True)


if __name__ == '__main__':
    if sys.argv[1:2] == ['rerun']:
        asyncio.run(rerun(sys.argv[2]))
    elif sys.argv[1:2] == ['heldout_tool']:
        asyncio.run(heldout_tool())
    elif sys.argv[1:2] in (['dataset'], ['heldout']):
        asyncio.run(main(sys.argv[1]))
    else:
        sys.exit(__doc__)
