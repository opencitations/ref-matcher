import json
import csv
import hashlib
from collections import OrderedDict
from typing import Any, Dict, List, Optional, Set, Tuple
from dataclasses import dataclass
# rapidfuzz is the maintained successor to fuzzywuzzy with the same fuzz.* API.
# Keep a soft fallback so an old environment with fuzzywuzzy still works.
try:
    from rapidfuzz import fuzz
except ImportError:  # pragma: no cover - legacy fallback
    from fuzzywuzzy import fuzz
import xml.etree.ElementTree as ET

# Make the repo root importable so the bundled `data.grobid...` namespace
# package resolves regardless of the current working directory or how the
# script is launched (e.g. `python script/ReferenceMatchingTool.py`).
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.grobid.grobid_client.grobid_client import GrobidClient
from tqdm import tqdm
import time
import tempfile
import urllib.parse
import urllib.request
import argparse
from unidecode import unidecode
from bulk_doi import names_match, norm_name, normalize_doi
import unicodedata
import re
from glob import glob
from random import uniform
import pickle
from datetime import datetime
import logging
import threading
import tarfile
import traceback
from pathlib import Path
import asyncio
import aiohttp
import array
import bisect
import io
import itertools
from contextlib import asynccontextmanager
from logging.handlers import RotatingFileHandler

# Soft import: the tool stays usable (CLI / real env vars only) even when
# python-dotenv is not installed.
try:
    from dotenv import load_dotenv, find_dotenv
except ImportError:
    def load_dotenv(*args, **kwargs):
        return False

    def find_dotenv(*args, **kwargs):
        return ""


def _env(key: str, default, cast=str):
    """Read a typed environment variable with a fallback.

    Returns `default` when the variable is missing, empty, or when the cast
    fails (logging a warning in the latter case).
    """
    raw = os.environ.get(key)
    if raw is None or raw.strip() == "":
        return default
    try:
        return cast(raw.strip())
    except (ValueError, TypeError):
        logging.warning(f"Invalid value for {key}={raw!r}, using default {default!r}")
        return default


def _env_bool(key: str, default: bool) -> bool:
    """Read a boolean environment variable ('1/true/yes/on' -> True)."""
    raw = os.environ.get(key)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


# LOGGING SETUP
# Module loggers. Categorised messages go to dedicated child loggers, which route
# to their own files via logger *name* (no fragile per-message content scanning).
# They still propagate to the main log. Use logger.debug(...) for the verbose
# per-reference/per-result narration so the console stays readable at INFO.
logger = logging.getLogger("refmatch")
query_logger = logging.getLogger("refmatch.queries")
score_logger = logging.getLogger("refmatch.scores")
author_logger = logging.getLogger("refmatch.authors")


def setup_logging(log_level=logging.INFO, log_dir: str = "."):
    """
    Configure logging: a console handler gated at ``log_level`` plus rotating
    files that always capture full DEBUG detail.

    Routing is by logger name (``refmatch.queries`` -> queries log, etc.) rather
    than by scanning message text, so it is robust to wording/emoji changes.
    """
    try:
        os.makedirs(log_dir, exist_ok=True)
    except Exception:
        log_dir = "."

    root_logger = logging.getLogger()
    for handler in root_logger.handlers[:]:
        root_logger.removeHandler(handler)
    # Root stays at DEBUG so files can capture detail; each handler gates its own
    # output level (console = log_level, files = DEBUG/WARNING).
    root_logger.setLevel(logging.DEBUG)

    console_fmt = logging.Formatter(
        '%(asctime)s - %(levelname)s - %(message)s', datefmt='%H:%M:%S')
    file_fmt = logging.Formatter(
        '%(asctime)s - %(levelname)s - [%(name)s:%(funcName)s:%(lineno)d] - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S')

    # Force UTF-8 on the console stream so the emoji used in messages don't raise
    # UnicodeEncodeError on a legacy Windows code page (cp1252).
    try:
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    except (AttributeError, ValueError):
        pass
    console = logging.StreamHandler(sys.stdout)
    console.setLevel(log_level)
    console.setFormatter(console_fmt)
    root_logger.addHandler(console)

    def _rotating(filename: str, level: int) -> Optional[RotatingFileHandler]:
        try:
            handler = RotatingFileHandler(
                os.path.join(log_dir, filename),
                maxBytes=10 * 1024 * 1024, backupCount=5, encoding='utf-8')
            handler.setLevel(level)
            handler.setFormatter(file_fmt)
            return handler
        except Exception as e:
            print(f"Warning: Could not create log file {filename}: {e}")
            return None

    # Main + errors logs capture everything via the root logger.
    for filename, level in [
        ('reference_matching_main.log', logging.DEBUG),
        ('reference_matching_errors.log', logging.WARNING),
    ]:
        handler = _rotating(filename, level)
        if handler:
            root_logger.addHandler(handler)

    # Category logs are attached to their named child loggers. Clear any previous
    # handlers first so repeated setup_logging() calls don't duplicate output.
    for logger_name, filename in [
        ('refmatch.authors', 'reference_matching_authors.log'),
        ('refmatch.queries', 'reference_matching_queries.log'),
        ('refmatch.scores', 'reference_matching_scores.log'),
    ]:
        child = logging.getLogger(logger_name)
        for handler in child.handlers[:]:
            child.removeHandler(handler)
        handler = _rotating(filename, logging.DEBUG)
        if handler:
            child.addHandler(handler)  # also propagates to the main log

    return root_logger

# Call setup
# setup_logging(log_level=logging.INFO)
# print(">>> Loaded ReferenceMatchingTool.py at", __file__)

class ReferenceMatchingError(Exception):
    """Base exception for reference matching errors"""
    pass


class QueryExecutionError(ReferenceMatchingError):
    """Error executing SPARQL query"""
    def __init__(self, message: str, query: str = None, attempt: int = None):
        self.query = query
        self.attempt = attempt
        super().__init__(message)

class RateLimitError(QueryExecutionError):
    """Rate limit exceeded"""
    pass


class QueryTimeoutError(QueryExecutionError):
    """QLever stopped the query at its time limit. QLever answers 429 here too, with
    "Operation timed out" in the body: retrying the same query cannot help."""
    pass

class ServerError(QueryExecutionError):
    """Server error (5xx)"""
    pass

@dataclass
class MatcherConfig:
    """Configuration for reference matching"""
    # Timeouts and retries
    default_timeout: int = 600
    max_retries: int = 3
    
    # Year validation
    min_year: int = 1700
    max_year: int = datetime.now().year + 1
    
    # Metadata Scoring - Max Scoring == 48
    doi_exact_score: int = 15     
    author_exact_match_score: int = 7  
    title_exact_score: int = 14     
    title_95_score: int = 13
    title_90_score: int = 13
    title_85_score: int = 12
    title_80_score: int = 11
    title_75_score: int = 10
    # partial_ratio finds the shorter title inside the longer one: a very short Meta
    # title ("Re", "Preface") scores against any long reference title that contains it.
    # False drops it from the title similarity (max of ratio, token_sort, token_set).
    title_partial_ratio: bool = True
    year_exact_score: int = 1
    year_adjacent_score: int = 0 # Kept for statistical purposes
    volume_match_score: int = 3 
    page_match_score: int = 8 
    
    matching_threshold: int = 26 # Approximately 54.5 % of the max scoring
    threshold_adjustment: float = 0.9
    # When True and the best score lands within `threshold_adjustment` of the
    # threshold, the threshold is lowered to that fraction (see
    # apply_threshold_adjustment). Set False to enforce the raw threshold.
    enable_threshold_adjustment: bool = True
    # The relaxed "retry without year" pass accepts a match scoring at least this
    # fraction of the threshold.
    no_year_threshold_factor: float = 0.9
    # Skip work that cannot change a match (same matches; the diagnostic scores of
    # UNMATCHED references may be lower, since candidates that cannot reach the
    # threshold are not fetched): a pass whose reference cannot reach the lowest
    # accepting score, the details of candidates that cannot reach it, the
    # remaining detail groups once a match is found. Set False to record every
    # candidate's score (e.g. runs with a no-accept threshold).
    skip_unreachable: bool = True

    # Results of identical SPARQL queries are reused (LRU, keyed by the exact
    # query text). The GROBID and "without year" passes re-issue many queries
    # that the first pass already ran; with the cache they cost no request.
    # 0 disables the cache.
    query_cache_size: int = 50_000

    # Name of a QLever materialized view (columns name, br) holding the chain
    # foaf:familyName <- pro:isHeldBy <- pro:isDocumentContextFor, built once with
    # SELECT ?name ?br WHERE { ?a foaf:familyName ?name . ?role pro:isHeldBy ?a .
    # ?br pro:isDocumentContextFor ?role . } (esperimenti_revisione/prova_vista.sh).
    # The author queries then read the surname's block of the view instead of
    # walking the chain: same candidates, 2-6x faster on common surnames.
    # Empty = plain triples (any endpoint).
    author_view: str = ''
    # Same, for author_title, with a third column: (name, br, title), built with
    # SELECT ?name ?br ?title WHERE { <the chain above> ?br dcterms:title ?title . }.
    # The title REGEX then runs on the surname's block, without joining all titles:
    # same candidates, 10-100x faster except on the very commonest surnames.
    author_title_view: str = ''
    # Same for the volume chain fabio:hasSequenceIdentifier <- frbr:partOf (issue)
    # <- frbr:partOf (br): a (vol, br) view for year_author_volume, and a
    # (vol, page, br, embodiment) view, adding ?br frbr:embodiment ?embodiment .
    # ?embodiment prism:startingPage ?page, for year_volume_page (a common volume
    # number such as "1" walked tens of thousands of volumes: 1-6 s -> ~0.01 s).
    volume_view: str = ''
    volume_page_view: str = ''
    # (name, page, br, embodiment) view for year_author_page: the author chain plus
    # ?br frbr:embodiment ?embodiment . ?embodiment prism:startingPage ?page.
    author_page_view: str = ''

    # No author queries (author_title, year_author_page, year_author_volume) when the
    # surname is just an initial ("A.", "C.S."), as Crossref sometimes records it. On 2,000
    # references of the dump they cost 2.7% of the time and gave no match; the matches of
    # the sample stayed identical. Off by default (the paper's runs did not use it).
    skip_initial_surnames: bool = False

    # author_title on common surnames from a local copy of the surname's block of the
    # author-title view, downloaded once, instead of QLever's REGEX over the block (~15 s
    # per query on Wang/Zhang/Li). Used when the block has at least this many rows; 0 = off.
    # Needs author_title_view. On 321 references of the dump with the 30 commonest surnames
    # the outcomes stayed identical and author_title went from 6.9 to 0.6 s a reference.
    surname_block_min: int = 0
    surname_block_cache_rows: int = 8_000_000

    # GROBID's starting page fills an empty Crossref page. On 2,000 references of the dump:
    # +1 match and 2 matches with +8 points, 3% slower. Off by default: it changes the
    # results, so the paper's runs did not use it.
    grobid_page: bool = False

    # Rate limiting
    requests_per_second: float = 2.5
    burst_size: int = 10

    # Concurrency
    max_concurrent_references: int = 10  # References processed in parallel (was hardcoded)

    # Batch processing
    default_batch_size: int = 3
    default_pause_duration: int = 0
    default_error_threshold: int = 5
    checkpoint_interval: int = 10

    @property
    def year_range(self) -> Tuple[int, int]:
        return (self.min_year, self.max_year)

# Default config instance
DEFAULT_CONFIG = MatcherConfig()
DEFAULT_GROBID_CONFIG = "grobid_config.json"
# Default SPARQL endpoint (production). Overridable via SPARQL_ENDPOINT / --endpoint.
DEFAULT_SPARQL_ENDPOINT = "https://sparql.opencitations.net/meta"
DEFAULT_YEAR_RANGE = DEFAULT_CONFIG.year_range
DEFAULT_TIMEOUT = DEFAULT_CONFIG.default_timeout
DEFAULT_MAX_RETRIES = DEFAULT_CONFIG.max_retries

# SCORING_CONFIG for backward compatibility
SCORING_CONFIG = {
    'doi_exact': DEFAULT_CONFIG.doi_exact_score,  
    'year_exact': DEFAULT_CONFIG.year_exact_score,
    'year_adjacent': DEFAULT_CONFIG.year_adjacent_score,
    'title_exact': DEFAULT_CONFIG.title_exact_score,
    'title_95': DEFAULT_CONFIG.title_95_score,
    'title_90': DEFAULT_CONFIG.title_90_score,
    'title_85': DEFAULT_CONFIG.title_85_score,
    'title_80': DEFAULT_CONFIG.title_80_score,
    'title_75': DEFAULT_CONFIG.title_75_score,
    'volume_match': DEFAULT_CONFIG.volume_match_score,
    'author_exact_match': DEFAULT_CONFIG.author_exact_match_score,
    'page_match': DEFAULT_CONFIG.page_match_score,
    'threshold_adjustment': DEFAULT_CONFIG.threshold_adjustment
}

@dataclass
class Reference:
    """Class to store reference metadata"""
    year: str = ""
    volume: str = ""
    first_page: str = ""
    first_author_lastname: str = ""
    article_title: str = ""
    volume_title: str = ""
    journal_title: str = ""
    doi: str = ""
    unstructured: str = ""

    def get_main_title(self) -> str:
        return self.article_title or self.volume_title or self.journal_title or ""

def normalize_reference_safe(ref: Reference) -> Reference:
    """Safely normalize reference fields with comprehensive error handling."""
    try:
        # DOI normalization with type checking
        if ref.doi:
            doi = str(ref.doi).strip().lower() if ref.doi else ""
            
            if doi:
                # Remove common prefixes
                for prefix in ['doi:', 'https://doi.org/', 'http://doi.org/', 
                              'https://dx.doi.org/', 'http://dx.doi.org/']:
                    if doi.startswith(prefix.lower()):
                        doi = doi[len(prefix):].strip()
                        break
                
                # Only normalize if we have a valid string
                if doi:
                    try:
                        doi = doi.replace('\\/', '/')
                        ref.doi = unicodedata.normalize("NFC", doi)
                    # Keep original if normalization fails
                    except (TypeError, ValueError) as e:
                        logging.info(f"Error normalizing DOI '{doi}': {e}")
                        ref.doi = doi  
                else:
                    ref.doi = ""
                # la stessa riparazione dei DOI sporchi del bulk; se non ne esce un "10." resta com'era
                ref.doi = normalize_doi(ref.doi) or ref.doi

        # Text field normalization with type checking
        for attr in ["first_author_lastname", "article_title", "volume_title", 
                    "journal_title", "year", "volume", "first_page"]:
            try:
                value = getattr(ref, attr, None)
                
                if value is None:
                    setattr(ref, attr, "")
                    continue
                
                # Ensure it's a string
                value = str(value).strip() if value else ""
                
                if value:
                    # Apply unicode normalization
                    try:
                        value = unicodedata.normalize("NFC", value)
                    except (TypeError, ValueError) as e:
                        logging.info(f"Error normalizing {attr} '{value[:50]}': {e}")
                        # Keep original value if normalization fails
                
                setattr(ref, attr, value)
                
            except Exception as e:
                logging.info(f"Error processing field {attr}: {e}")
                setattr(ref, attr, "")

        return ref
        
    except Exception as e:
        logging.error(f"Critical error normalizing reference: {e}")
        # Return reference as-is rather than failing completely
        return ref

def normalize_for_fuzzy_title(s: str) -> str:
    """Normalize title for fuzzy matching with specific error handling"""
    if not s:
        return ""
    
    try:
        # Correct character mappings
        repl = {
            # Dashes and hyphens
            '\u2013': '-', '\u2014': '-', '\u2212': '-',  # en-dash, em-dash, minus
            # Quotation marks
            '\u201c': '"', '\u201d': '"', '\u2018': "'", '\u2019': "'",
            '\u00b4': "'", '\u00a8': '"',  # acute accent, diaeresis
            # Ellipsis
            '\u2026': '...',
            # Greek letters (common in scientific texts)
            '\u03b1': 'alpha', '\u03b2': 'beta', '\u03b3': 'gamma', '\u03b4': 'delta',
            '\u03b5': 'epsilon', '\u03b6': 'zeta', '\u03b7': 'eta', '\u03b8': 'theta',
            '\u03c9': 'omega', '\u03a9': 'Omega',
            # Special patterns
            '\u03c93': 'omega3', '\u03c9-3': 'omega-3',
            '(1)H': '1H', '(13)C': '13C',
            'â€"': '-', 'â€"': '-'
        }
        
        for old, new in repl.items():
            s = s.replace(old, new)

        # Transliterate and normalize
        t = unidecode(s).lower().strip()

        # Refinements
        t = t.rstrip('.!?;:')  # ← AGGIUNGI: ; e :
        # Keep only letters, numbers, spaces, hyphens
        t = re.sub(r'[^a-z0-9\s\-]', '', t)
        # Compact whitespace
        t = ' '.join(t.split())
        return t
        
    except UnicodeDecodeError as e:
        logging.info(f"Unicode decode error in title normalization: {e}")
        return str(s).lower().strip()
    except AttributeError as e:
        logging.info(f"AttributeError in title normalization (input type: {type(s)}): {e}")
        return str(s).lower().strip() if s else ""
    except Exception as e:
        logging.error(f"Unexpected error normalizing title '{str(s)[:50]}...': {e}")
        return str(s).lower().strip() if s else ""

def extract_year_value(year_str, year_range: Tuple[int, int] = None) -> Optional[int]:
    """Extract a 4-digit year within the valid range, or None.

    Single source of truth used by every ``_extract_year`` method.
    """
    if year_range is None:
        year_range = DEFAULT_YEAR_RANGE
    if not year_str:
        return None
    try:
        year = int(year_str)
    except (ValueError, TypeError):
        match = re.search(r'\b(17|18|19|20)\d{2}\b', str(year_str))
        if not match:
            logging.debug(f"Could not extract valid year from: {year_str}")
            return None
        year = int(match.group())
    if year_range[0] <= year <= year_range[1]:
        return year
    logging.debug(f"Year {year} outside valid range {year_range}")
    return None


def normalize_author_name(name: str) -> str:
    """Normalise an author surname for exact matching (lowercase, collapse spaces)."""
    if not name:
        return ""
    return ' '.join(name.lower().strip().split())


def author_names_match(ref_name: str, result_name: str) -> bool:
    """Same tolerant surname comparison as the bulk DOI check: accents,
    punctuation, initials, particles and word order ignored ("van den Bos" /
    "Bos"), plus a strict similarity (>= 0.92) on words of 5+ letters for typos.
    The title has always been compared fuzzily; the surname used to be exact."""
    return names_match(ref_name or '', {norm_name(result_name or '')})


def surname_variants(name: str) -> List[str]:
    """The surname as written plus capitalised and accent-free forms, for the
    exact (index-backed) lookups in the queries: "MÜLLER" also finds "Müller"
    and "Muller". A real fuzzy lookup would scan millions of surnames."""
    name = ' '.join((name or '').split())
    if not name:
        return []
    plain = unidecode(name)
    out: List[str] = []
    for v in (name, name.title(), plain, plain.title()):
        if v and v not in out:
            out.append(v)
    return out


def sparql_quote_escape(s: str) -> str:
    """Escape text for a quoted SPARQL literal. ORDER MATTERS: backslashes first, then quotes.
    A backslash is written \\u005C\\u005C, not \\\\: SPARQL decodes \\uXXXX before parsing,
    also inside strings, so a literal '\\u0026' in the data, written \\\\u0026, became '\\&'
    and the whole query failed with HTTP 400."""
    return s.replace('\\', '\\u005C\\u005C').replace('"', '\\"').replace("'", "\\'")


def is_initial_surname(s: str) -> bool:
    """'A.', 'C.S.', 'J.-P.', 'K': an initial where the surname should be ('Li', 'Ng' are not)."""
    t = re.sub(r'[.\-\s]', '', s or '')
    return bool(t) and len(t) <= 2 and t.isupper() and ('.' in (s or '') or len(t) == 1)


def _sparql_unquote(s: str) -> str:
    """Inverse of sparql_quote_escape, for a literal read back from a query."""
    return s.replace('\\u005C\\u005C', '\\').replace('\\"', '"').replace("\\'", "'")


def _fold(s: str) -> str:
    """Lower-cased text for the prefilter: str.lower() (C speed), per character only where
    it changes the length ('İ' -> 'i̇'), which is rare."""
    low = s.lower()
    return low if len(low) == len(s) else ''.join(c2 if len(c2 := c.lower()) == 1 else c for c in s)


class SurnameBlock:
    """One surname's (br, title) rows of the author-title view, packed in UTF-8 byte strings.

    author_title keeps the works whose title matches REGEX(w1.*w2.*..., "i"): a matching
    title contains every word, case aside. The titles whose lower-cased form contains the
    longest word (one C-speed scan of the block) are a superset of the matches, and the
    same regex then decides: same candidates, by construction. ~250 bytes a row (a
    per-word index took ~1.3 KB a row: 21 GB on a 2,000-reference sample)."""

    def __init__(self, rows: List[Tuple[str, str]]):
        def pack(items, sep):
            enc = [x.encode('utf-8') for x in items]
            return sep.join(enc) + sep, array.array('Q', itertools.accumulate(
                (len(x) + 1 for x in enc), initial=0))
        self.n = len(rows)
        self.br, self.br_off = pack([r[0] for r in rows], b'\n')
        self.text, self.off = pack([r[1] for r in rows], b'\x00')
        self.fold, self.foff = pack([_fold(r[1]) for r in rows], b'\x00')

    def _get(self, buf, off, i: int) -> str:
        return buf[off[i]:off[i + 1] - 1].decode('utf-8')

    def match(self, words: List[str], rx) -> List[str]:
        w, ids, pos = _fold(max(words, key=len)).encode('utf-8'), [], 0
        while (pos := self.fold.find(w, pos)) >= 0:
            i = bisect.bisect_right(self.foff, pos) - 1
            ids.append(i)
            pos = self.foff[i + 1]              # next title
        return [self._get(self.br, self.br_off, i) for i in ids
                if rx.search(self._get(self.text, self.off, i))]


def check_view(endpoint: str, view: str, first: str) -> None:
    """Raise ValueError unless `endpoint` answers a query on the materialized view `view`, asked
    as the tool asks it: first column fixed (`first` = 'name' or 'vol'), ?br read. QLever answers
    HTTP 500 to a view read with no column fixed, even if the view exists."""
    value = 'Smith' if first == 'name' else '1'
    q = ('PREFIX view: <https://qlever.cs.uni-freiburg.de/materializedView/>\n'
         f'SELECT ?br WHERE {{ SERVICE view:{view} {{ [ view:column-{first} '
         f'"{value}"^^<http://www.w3.org/2001/XMLSchema#string> ; view:column-br ?br ] }} }} LIMIT 1')
    req = urllib.request.Request(endpoint, data=urllib.parse.urlencode({'query': q}).encode(),
                                 headers={'Accept': 'application/sparql-results+json'})
    try:
        json.load(urllib.request.urlopen(req, timeout=120))
    except Exception as e:
        raise ValueError(f"view {view}: the endpoint {endpoint} does not answer queries on that "
                         f"materialized view ({e}); it needs a QLever >= 0.5.37 where the view was built") from e


def escape_regex_literal(text: str) -> str:
    """Escape SPARQL-bound text so it is treated literally inside REGEX()."""
    return re.escape(text) if text else ""


_OPTIONAL_RE = re.compile(r'\bOPTIONAL\s*\{')
# Every group that opens with WHERE { or OPTIONAL { gets the candidates' VALUES.
_GROUP_RE = re.compile(r'\b(?:WHERE|OPTIONAL)\s*\{')
DETAILS_GROUP = 15  # candidates per details request


def _strip_optional_blocks(sparql: str) -> str:
    """Remove every top-level OPTIONAL { ... } block (nested ones go with it).

    Braces inside "..." literals (titles, surnames) are not counted.
    """
    out, i = [], 0
    while True:
        m = _OPTIONAL_RE.search(sparql, i)
        if not m:
            out.append(sparql[i:])
            return ''.join(out)
        j = m.start()
        out.append(sparql[i:j])
        k = m.end() - 1
        depth, in_str, n = 0, False, k
        while n < len(sparql):
            ch = sparql[n]
            if in_str:
                if ch == '\\':
                    n += 1
                elif ch == '"':
                    in_str = False
            elif ch == '"':
                in_str = True
            elif ch == '{':
                depth += 1
            elif ch == '}':
                depth -= 1
                if depth == 0:
                    break
            n += 1
        i = n + 1


def new_stats_dict(include_grobid: bool = True, include_files: bool = False) -> Dict:
    """Single source of truth for the processing-stats schema.

    Replaces the five near-identical dict literals that previously drifted apart
    (one even had a duplicated ``doi_matches`` key).
    """
    stats = {
        'total_references': 0,
        'matches_found': 0,
        'errors': 0,
        'query_types': {},
        'refs_with_author': 0,
        'author_exact_matches': 0,
        'refs_with_title': 0,
        'title_exact_matches': 0,
        'title_fuzzy_matches': 0,
        'refs_with_year': 0,
        'year_exact_matches': 0,
        'year_adjacent_matches': 0,
        'refs_with_volume': 0,
        'volume_matches': 0,
        'refs_with_page': 0,
        'page_matches': 0,
        'refs_with_doi': 0,
        'doi_matches': 0,
    }
    if include_grobid:
        stats['grobid_fallbacks'] = 0
        stats['grobid_successes'] = 0
    if include_files:
        stats.update({
            'files_processed': 0,
            'files_with_errors': 0,
            'empty_files': 0,
            'total_files_attempted': 0,
        })
    return stats


def apply_threshold_adjustment(best_score: int, threshold: int,
                               adjustment_factor: float = None,
                               enabled: bool = True) -> int:
    """
    Apply dynamic threshold adjustment.

    When ``enabled`` and the best score lands within ``adjustment_factor`` of the
    threshold, the threshold is lowered to that fraction. Pass ``enabled=False``
    (config.enable_threshold_adjustment) to enforce the raw threshold.
    """
    if not enabled:
        return threshold

    # Use config value if not provided
    if adjustment_factor is None:
        adjustment_factor = DEFAULT_CONFIG.threshold_adjustment

    # Calculate trigger point (when to apply adjustment)
    adjustment_trigger = threshold * adjustment_factor

    if best_score >= adjustment_trigger:
        adjusted = int(adjustment_trigger)
        logging.debug(
            f"Threshold adjustment: {threshold} → {adjusted} "
            f"(score={best_score} >= {adjustment_trigger:.1f}, factor={adjustment_factor})"
        )
        return adjusted

    return threshold

def tei_doi(elem: ET.Element, ns: Dict) -> str:
    """DOI of a TEI reference: <idno type="DOI"> (or "doi"), else <ptr type="DOI" target=...>."""
    for t in ('DOI', 'doi'):
        idno = elem.find(f'.//tei:idno[@type="{t}"]', ns)
        if idno is not None and idno.text:
            return idno.text.strip()
    ptr = elem.find('.//tei:ptr[@type="DOI"]', ns)
    if ptr is not None and ptr.get('target'):
        return ptr.get('target').replace('https://doi.org/', '').replace('http://dx.doi.org/', '').strip()
    return ''

class GrobidProcessor:
    """Improved Grobid processor with robust path resolution"""
    
    @staticmethod
    def find_config_file(custom_path: Optional[str] = None) -> str:
        """Find Grobid config with multiple fallback strategies"""
        
        # Priority 1: Custom path provided
        if custom_path and os.path.exists(custom_path):
            return custom_path
        
        # Priority 2: Environment variable
        env_config = os.environ.get('GROBID_CONFIG_PATH')
        if env_config and os.path.exists(env_config):
            return env_config
        
        # Priority 3: Current directory and common locations
        search_paths = [
            # Current directory
            DEFAULT_GROBID_CONFIG,
            'grobid.json',
            'config.json',
            
            # User home directory
            os.path.join(os.path.expanduser("~"), ".grobid", "config.json"),
            
            # Script directory
            os.path.join(os.path.dirname(os.path.abspath(__file__)), "grobid_config.json"),
            
            # Common config locations
            os.path.join("config", "grobid.json"),
            os.path.join("conf", "grobid.json"),
            
            # Project root (if running from src/)
            os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 
                        "data", "grobid", "config.json"),
            
            # Common project structures
            os.path.join(os.getcwd(), "data", "grobid", "config.json"),
        ]
        
        for path in search_paths:
            if os.path.exists(path):
                logging.debug(f"Found Grobid config at: {path}")  # Changed from INFO
                return path
        
        # Priority 4: Search in parent directories (up to 3 levels)
        current = os.path.abspath(__file__)
        for _ in range(3):
            current = os.path.dirname(current)
            potential = os.path.join(current, "data", "grobid", "config.json")
            if os.path.exists(potential):
                logging.debug(f"Found Grobid config at: {potential}")
                return potential
        
        # Not found anywhere
        raise FileNotFoundError(
            f"Grobid config file not found. Searched locations:\n" + 
            "\n".join(f"  - {p}" for p in search_paths) +
            f"\n\nYou can:\n"
            f"1. Create a config file at any of the above locations\n"
            f"2. Set GROBID_CONFIG_PATH environment variable\n"
            f"3. Pass config_path parameter explicitly"
        )

    def __init__(self, config_path: Optional[str] = None):
        """Initialize config finding"""
        try:
            config_path = self.find_config_file(config_path)
            self.client = GrobidClient(config_path=config_path)
            # the single-citation fallback talks to the REST API directly
            with open(config_path, encoding='utf-8') as f:
                self.server = (json.load(f).get('grobid_server')
                               or 'http://localhost:8070').rstrip('/')

            logging.debug(f"Grobid client initialized for thread {threading.get_ident()}")
            
        except FileNotFoundError as e:
            raise FileNotFoundError(str(e))
        except Exception as e:
            raise RuntimeError(f"Failed to initialize Grobid client: {e}")

    @staticmethod
    def _has_fields(ref: Optional[Reference]) -> bool:
        return bool(ref and (ref.year or ref.first_author_lastname or ref.article_title
                             or ref.volume or ref.first_page or ref.doi))

    def process_unstructured_reference(self, unstructured_text: str) -> Optional[Reference]:
        """Parse a citation string: processCitationList first, processCitation as fallback.

        On some strings processCitationList yields nothing (on GROBID 0.9.1 it even
        answers HTTP 500, NullPointerException at GrobidRestProcessString:372),
        while processCitation - a different code path on the same server - parses
        them fine: measured 30/30 on the citations the list endpoint dropped.
        """
        if not unstructured_text:
            return None
        # processCitationList reads ONE CITATION PER LINE: a line break inside the
        # string (common in Crossref, from PDF wrapping) splits it in two and the
        # title ends up in a second "citation" that is discarded. Measured: 29% of
        # citation strings contain one; collapsing them lifts the title score on
        # those from 10.57 to 13.80 points out of 14.
        unstructured_text = " ".join(unstructured_text.split())
        ref = self._process_citation_list(unstructured_text)
        if self._has_fields(ref):
            return ref
        single = self._process_citation_single(unstructured_text)
        if self._has_fields(single):
            logging.debug("Grobid: recovered via processCitation fallback")
            return single
        return ref

    def _process_citation_single(self, text: str) -> Optional[Reference]:
        if not text or not text.strip():
            return None
        try:
            data = urllib.parse.urlencode(
                {'citations': text, 'consolidateCitations': '0'}).encode('utf-8')
            req = urllib.request.Request(f"{self.server}/api/processCitation", data=data)
            with urllib.request.urlopen(req, timeout=60) as resp:
                body = resp.read().decode('utf-8', errors='ignore')
        except Exception as e:
            logging.debug(f"Grobid processCitation failed: {e}")
            return None
        if not body.strip():
            return None
        # the answer is a bare <biblStruct> with no namespace: wrap it so that
        # _parse_tei_xml, which searches the TEI namespace, reads it as usual
        tei = ('<TEI xmlns="http://www.tei-c.org/ns/1.0"><text><back><listBibl>'
               + body + '</listBibl></back></text></TEI>')
        with tempfile.TemporaryDirectory() as temp_dir:
            path = os.path.join(temp_dir, "single.tei.xml")
            with open(path, "w", encoding="utf-8") as f:
                f.write(tei)
            return self._parse_tei_xml(path)

    def _process_citation_list(self, unstructured_text: str) -> Optional[Reference]:
        """
        Comprehensive error handling for Grobid processing
        """
        if not unstructured_text or not unstructured_text.strip():
            return None

        try:
            # Clean the text to remove problematic characters
            try:
                # Ensure text is properly decoded/encoded
                if isinstance(unstructured_text, bytes):
                    unstructured_text = unstructured_text.decode('utf-8', errors='ignore')
                else:
                    # Re-encode to UTF-8 to clean up any encoding issues
                    unstructured_text = unstructured_text.encode('utf-8', errors='ignore').decode('utf-8')
            except Exception as e:
                logging.info(f"Text encoding cleanup failed: {e}")
                # Continue with original text
            
            with tempfile.TemporaryDirectory() as temp_dir:
                input_path = os.path.join(temp_dir, "input")
                output_path = os.path.join(temp_dir, "output")
                os.makedirs(input_path, exist_ok=True)
                os.makedirs(output_path, exist_ok=True)

                # Write the unstructured citation string
                input_file = os.path.join(input_path, "ref.txt")
                with open(input_file, "w", encoding="utf-8") as f:
                    f.write(unstructured_text)

                # Call Grobid with timeout
                try:
                    self.client.process(
                        "processCitationList", 
                        input_path, 
                        output=output_path, 
                        n=1, 
                        verbose=False
                    )
                except UnicodeDecodeError as e:
                    logging.info(f"Grobid unicode error: {e}")
                    return None
                except Exception as e:
                    logging.info(f"Grobid processing failed: {e}")
                    return None

                # Find TEI XML output
                tei_files = list(Path(output_path).glob("*.tei.xml"))
                if not tei_files:
                    logging.debug("No TEI XML file generated by Grobid")
                    return None

                return self._parse_tei_xml(str(tei_files[0]))

        except Exception as e:
            logging.error(f"Error in Grobid processing: {e}")
            return None

    def _parse_tei_xml(self, xml_file: str) -> Optional[Reference]:
        """Enhanced TEI XML parsing with comprehensive error handling"""
        try:
            # Parse XML with explicit encoding handling
            try:
                # Try UTF-8 first
                tree = ET.parse(xml_file)
                root = tree.getroot()
            except (ET.ParseError, UnicodeDecodeError):
                # If UTF-8 fails, read as binary and decode manually
                try:
                    with open(xml_file, 'rb') as f:
                        content = f.read()
                        # Try to decode, replacing problematic bytes
                        try:
                            text = content.decode('utf-8', errors='replace')
                        except (UnicodeDecodeError, LookupError):
                            text = content.decode('latin-1', errors='replace')
                        root = ET.fromstring(text.encode('utf-8'))
                except Exception as e:
                    logging.error(f"Could not parse TEI XML {xml_file}: {e}")
                    return None
            except FileNotFoundError:
                logging.error(f"TEI file not found: {xml_file}")
                return None
            except Exception as e:
                logging.error(f"Unexpected error reading TEI file {xml_file}: {e}")
                return None
            
            ns = {'tei': 'http://www.tei-c.org/ns/1.0'}
            ref = Reference()
            try:
                # Extract year
                date = root.find('.//tei:date', ns)
                if date is not None:
                    when = date.get('when', '')
                    if when and len(when) >= 4:
                        ref.year = when[:4]
                # Extract first author's surname
                author = root.find('.//tei:author', ns)
                if author is not None:
                    surname = author.find('.//tei:surname', ns)
                    if surname is not None and surname.text:
                        ref.first_author_lastname = surname.text.strip()
                # Extract title
                title = root.find('.//tei:title', ns)
                if title is not None and title.text:
                    ref.article_title = title.text.strip()
                # Extract volume and page
                for scope in root.findall('.//tei:biblScope', ns):
                    unit = scope.get('unit', '')
                    if unit == 'volume' and scope.text:
                        ref.volume = scope.text.strip()
                    elif unit == 'page' and scope.text:
                        ref.first_page = scope.text.split('-')[0].strip()
                
                ref.doi = tei_doi(root, ns)
                return ref
                
            except AttributeError as e:
                logging.error(f"Missing expected XML structure in {xml_file}: {e}")
                return None
            except Exception as e:
                logging.error(f"Error extracting data from TEI XML {xml_file}: {e}")
                return None
        except Exception as e:
            logging.error(f"Unexpected error in _parse_tei_xml for {xml_file}: {e}")
            return None


class ImprovedRateLimiter:
    """
    Token bucket rate limiter for async operations
    Allows burst traffic while maintaining average rate
    """
    
    def __init__(self, requests_per_second: float = 2.5, burst_size: int = 10):
        """
        Args:
            requests_per_second: Average rate (e.g., 2.5 = one request every 0.4s)
            burst_size: Maximum concurrent requests allowed
        """
        self.rate = requests_per_second
        self.burst_size = burst_size
        self.tokens = float(burst_size)
        self.last_update = time.time()
        self._lock = asyncio.Lock()
        self._semaphore = asyncio.Semaphore(burst_size)
        self._429_count = 0
        self._last_429_time = 0.0
        # After a 429 no token is granted before this instant, to any caller.
        self._pause_until = 0.0

        logging.info(f"Rate limiter initialized: {requests_per_second} req/s, burst={burst_size}")

    async def _wait_pause(self):
        """Sleep through an active post-429 pause and restart the bucket empty."""
        now = time.time()
        if now < self._pause_until:
            await asyncio.sleep(self._pause_until - now)
            self.tokens = 0.0
            self.last_update = time.time()

    async def acquire(self):
        """Acquire permission to make a request"""
        # Limit concurrent requests
        async with self._semaphore:
            async with self._lock:
                await self._wait_pause()
                now = time.time()

                # Refill tokens based on time elapsed
                elapsed = now - self.last_update
                self.tokens = min(self.burst_size, self.tokens + elapsed * self.rate)
                self.last_update = now

                # Wait if no tokens available
                if self.tokens < 1.0:
                    wait_time = (1.0 - self.tokens) / self.rate
                    logging.debug(f"Rate limit: waiting {wait_time:.2f}s for token")
                    await asyncio.sleep(wait_time)
                    self.tokens = 0.0
                    # The wait just consumed the refill up to now: without this the
                    # next call re-credits the same interval and goes through
                    # immediately, i.e. ~2x the configured rate under sustained load.
                    self.last_update = time.time()
                    # A 429 may have arrived while we were waiting for the token.
                    await self._wait_pause()
                else:
                    self.tokens -= 1.0

                logging.debug(f"Token acquired. Remaining: {self.tokens:.2f}")


    async def handle_429(self, attempt: int = 0) -> float:
        """Handle 429 rate limit response.

        Pauses every request sharing this limiter for the backoff, not only the
        one that got the 429. It deliberately does not take the lock: callers
        queued on acquire() must see the pause as soon as the 429 is received.
        """
        self._429_count += 1
        self._last_429_time = time.time()

        # Exponential backoff
        wait_time = min(60, (2 ** attempt) * 5)

        self._pause_until = max(self._pause_until, time.time() + wait_time)
        self.tokens = 0.0

        logging.warning(f"⚠️ 429 Rate Limit Hit! (count: {self._429_count})")
        logging.warning(f"   Backing off for {wait_time:.1f}s")

        return wait_time
        
    def get_stats(self) -> dict:
        """Get rate limiter statistics"""
        return {
            'tokens': self.tokens,
            'rate': self.rate,
            'burst_size': self.burst_size,
            '429_count': self._429_count
        }

class QueryCache:
    """LRU cache of SPARQL results, keyed by the exact query text.

    The same query always returns the same bindings (Meta does not change during
    a run), so reusing them cannot change any score or decision. Entries are
    copied on the way in and out because the matching loop adds 'score' and
    'query_type' to the result dicts it picks. Only successful responses are
    stored (empty result lists included); failed queries are not.
    """

    def __init__(self, max_entries: int = 50_000, max_bindings: int = 200):
        self.max_entries = max_entries
        self.max_bindings = max_bindings  # very large results are not kept
        self._data: "OrderedDict[bytes, List[Dict]]" = OrderedDict()
        self.hits = 0              # queries answered from the cache
        self.network_queries = 0   # queries sent to the endpoint (retries excluded)

    @staticmethod
    def _key(query: str) -> bytes:
        return hashlib.sha1(query.encode('utf-8')).digest()

    @staticmethod
    def _copy(bindings: List[Dict]) -> List[Dict]:
        return [{k: (dict(v) if isinstance(v, dict) else v) for k, v in b.items()}
                for b in bindings]

    def get(self, query: str) -> Optional[List[Dict]]:
        if self.max_entries <= 0:
            return None
        key = self._key(query)
        value = self._data.get(key)
        if value is None:
            return None
        self._data.move_to_end(key)
        self.hits += 1
        return self._copy(value)

    def put(self, query: str, bindings: List[Dict]) -> None:
        if self.max_entries <= 0 or len(bindings) > self.max_bindings:
            return
        key = self._key(query)
        self._data[key] = self._copy(bindings)
        self._data.move_to_end(key)
        while len(self._data) > self.max_entries:
            self._data.popitem(last=False)


class OpenCitationsMatcherThreadSafe:
    """Async matcher with rate limiting"""

    # surname blocks (surname_block_min): shared by every matcher of the run, since each
    # file opens its own matcher and would otherwise download the same block again
    _blocks: "OrderedDict[str, SurnameBlock]" = OrderedDict()   # surname -> block (LRU)
    _block_rows = [0]
    _block_sizes: Dict[str, int] = {}
    _block_locks: Dict[str, asyncio.Lock] = {}
    _build_lock = asyncio.Lock()

    def __init__(self, endpoint: str = DEFAULT_SPARQL_ENDPOINT,
             max_retries: int = None, timeout: int = None, config: MatcherConfig = None,
             query_cache: Optional[QueryCache] = None,
             rate_limiter: Optional["ImprovedRateLimiter"] = None):
        self.config = config or DEFAULT_CONFIG
        self.query_cache = query_cache
        self.endpoint = endpoint
        self.max_retries = max_retries or self.config.max_retries
        self.timeout = timeout or self.config.default_timeout
        # Pass a shared limiter to cap the request rate of the whole run. A new
        # limiter per matcher starts with a full bucket, so back-to-back files
        # (e.g. --pause-duration 0) would each get a free burst and together
        # exceed the configured rate.
        self.rate_limiter = rate_limiter or ImprovedRateLimiter(
            requests_per_second=self.config.requests_per_second,
            burst_size=self.config.burst_size
        )
        self.session = None
    
    async def __aenter__(self):
        """Async context manager with optimized connection pooling"""
        timeout = aiohttp.ClientTimeout(
                total=self.timeout,
                sock_connect=10  
            )        
        # Optimized connector. TLS verification is left enabled (the previous
        # ssl=False disabled certificate checking against the public HTTPS
        # endpoint, a needless MITM exposure).
        connector = aiohttp.TCPConnector(
            limit=100,
            limit_per_host=30,
            ttl_dns_cache=300,
            force_close=False,
            enable_cleanup_closed=True,
        )
        
        self.session = aiohttp.ClientSession(
            timeout=timeout,
            connector=connector
        )
        return self
    
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """Async context manager exit"""
        if self.session:
            await self.session.close()
    
    async def query_opencitations(self, sparql_query: str, query_type: str = "unknown",
                                  keep=None, stop=None) -> List[Dict]:
        """Run a matching query in two steps, with the same result as running it whole.

        On QLever an OPTIONAL that walks several hops (DOI, volume, pages,
        author) is evaluated over the whole dataset before being joined with
        the few candidates: 20-65 s per query instead of 0.1-4.5 s, and the
        load ends in 500/503 errors. So:
          1. the query without its OPTIONAL blocks returns the candidates ?br
             (an OPTIONAL never removes a solution, so the set is the same);
          2. the original query is run for DETAILS_GROUP candidates at a time,
             with VALUES ?br { ... } repeated at the top of every group
             (WHERE, subquery, OPTIONAL): QLever evaluates each group on its
             own, so the binding must be inside it (QLever issue #2429).
             Measured: 15 candidates in ~2 s, one request instead of 15.
        The union of the step-2 results is the original result.

        Optional, from the matching loop (skip_unreachable):
          keep(iri, titles, dois) -> bool  with more than DETAILS_GROUP candidates, their
              titles and DOIs are fetched first (one request per 500) and details are asked
              only for the candidates that can still reach the threshold;
          stop(rows) -> bool         detail groups are fetched one at a time and the loop
              stops once stop() is true for a group's rows (the caller would not look further).
        A reduced or interrupted result is not cached: it depends on the reference.
        """
        if not sparql_query or not _OPTIONAL_RE.search(sparql_query):
            return await self._execute_query(sparql_query, query_type)

        cache = self.query_cache
        if cache is not None:
            cached = cache.get(sparql_query)
            if cached is not None:
                return cached

        head, sep, where = sparql_query.partition('WHERE')
        select_start = head.index('SELECT')
        core = (head[:select_start] + 'SELECT DISTINCT ?br ' + sep
                + _strip_optional_blocks(where))
        candidates = None
        if query_type == 'author_title' and self.config.surname_block_min:
            candidates = await self._block_candidates(core)
        if candidates is None:
            candidates = [b['br']['value'] for b in
                          await self._execute_query(core, f"{query_type}:candidates")
                          if 'br' in b]
        complete = True
        if keep is not None and len(candidates) > DETAILS_GROUP:
            titles = {c: set() for c in candidates}
            dois = {c: set() for c in candidates}       # same request: each candidate's DOI
            for i in range(0, len(candidates), 500):
                v = 'VALUES ?br { ' + ' '.join(f'<{c}>' for c in candidates[i:i + 500]) + ' }'
                q = (head[:select_start] + 'PREFIX dcterms: <http://purl.org/dc/terms/>\n'
                     f'SELECT ?br ?t ?d WHERE {{ {v} OPTIONAL {{ {v} ?br dcterms:title ?t . }} '
                     f'OPTIONAL {{ {v} ?br datacite:hasIdentifier ?di . ?di datacite:usesIdentifierScheme datacite:doi ; '
                     f'literal:hasLiteralValue ?d . }} }}')
                for b in await self._execute_query(q, f"{query_type}:titles"):
                    if 't' in b:
                        titles[b['br']['value']].add(b['t']['value'])
                    if 'd' in b:
                        dois[b['br']['value']].add(b['d']['value'])
            kept = [c for c in candidates if keep(c, titles[c], dois[c])]
            complete = len(kept) == len(candidates)
            candidates = kept
        rows: List[Dict] = []
        for i in range(0, len(candidates), DETAILS_GROUP):
            group = candidates[i:i + DETAILS_GROUP]
            values = 'VALUES ?br { ' + ' '.join(f'<{c}>' for c in group) + ' } '
            fixed = _GROUP_RE.sub(lambda m: m.group(0) + ' ' + values, sep + where)
            new = await self._execute_query(head + fixed, f"{query_type}:details")
            rows.extend(new)
            # only the new group: stop() already said no to the earlier rows. Passing all
            # rows rescored them every group, quadratic: one 'Wang' reference with ~27,000
            # candidates kept the gold standard run busy for ~5 hours.
            if stop is not None and i + DETAILS_GROUP < len(candidates) and stop(new):
                complete = False
                break
        # same order as one request per candidate (ties in the score keep the first)
        order = {c: n for n, c in enumerate(candidates)}
        rows.sort(key=lambda b: order.get(b.get('br', {}).get('value'), len(order)))
        if cache is not None and complete:
            cache.put(sparql_query, rows)
        return rows

    async def _block_candidates(self, core: str) -> Optional[List[str]]:
        """author_title candidates from the surnames' local blocks (None = ask QLever)."""
        names = [_sparql_unquote(n) for n in re.findall(r'view:column-name "((?:[^"\\]|\\.)*)"\^\^', core)]
        m = re.search(r'REGEX\(\?title, "((?:[^"\\]|\\.)*)", "i"\)', core)
        if not names or not m:
            return None
        pattern = _sparql_unquote(m.group(1))
        if '\\\\' in pattern:              # an escaped backslash: the word split below is not safe
            return None
        words = [re.sub(r'\\(.)', r'\1', w) for w in pattern.split('.*')]
        view = re.search(r'SERVICE view:([\w-]+)', core).group(1)
        if await self._block_size(view, names[0]) < self.config.surname_block_min:
            return None
        rx = re.compile(pattern, re.I)
        out, seen = [], set()
        for n in names:                     # same variants, same order as the UNION
            for br in (await self._get_block(view, n)).match(words, rx):
                if br not in seen:
                    seen.add(br)
                    out.append(br)
        # the query also requires ?br prism:publicationDate: checked here on the few matches
        # (joining the date into the block download made it ~8x slower)
        dated = set()
        for i in range(0, len(out), 500):
            v = ' '.join(f'<{c}>' for c in out[i:i + 500])
            q = ('PREFIX prism: <http://prismstandard.org/namespaces/basic/2.0/>\n'
                 f'SELECT DISTINCT ?br WHERE {{ VALUES ?br {{ {v} }} ?br prism:publicationDate ?d . }}')
            dated.update(b['br']['value'] for b in await self._execute_query(q, 'author_title:dates'))
        return [c for c in out if c in dated]

    async def _block_size(self, view: str, name: str) -> int:
        if name not in self._block_sizes:
            q = ('PREFIX view: <https://qlever.cs.uni-freiburg.de/materializedView/>\n'
                 f'SELECT (COUNT(*) AS ?n) WHERE {{ SERVICE view:{view} {{ [ view:column-name '
                 f'"{sparql_quote_escape(name)}"^^<http://www.w3.org/2001/XMLSchema#string> ; '
                 'view:column-br ?br ; view:column-title ?t ] } }')
            r = await self._execute_query(q, 'author_title:block_size')
            self._block_sizes[name] = int(r[0]['n']['value']) if r else 0
        return self._block_sizes[name]

    async def _get_block(self, view: str, name: str) -> SurnameBlock:
        lock = self._block_locks.setdefault(name, asyncio.Lock())
        async with lock:                    # one download per surname, however many refs wait
            if name in self._blocks:
                self._blocks.move_to_end(name)
                return self._blocks[name]
            t0 = time.time()
            q = ('PREFIX view: <https://qlever.cs.uni-freiburg.de/materializedView/>\n'
                 f'SELECT ?br ?title WHERE {{ SERVICE view:{view} {{ [ view:column-name '
                 f'"{sparql_quote_escape(name)}"^^<http://www.w3.org/2001/XMLSchema#string> ; '
                 'view:column-br ?br ; view:column-title ?title ] } }')
            await self.rate_limiter.acquire()
            async with self.session.post(self.endpoint, data={'query': q},
                                         headers={'Accept': 'text/csv'},
                                         timeout=aiohttp.ClientTimeout(total=1800)) as resp:
                if resp.status != 200:
                    raise QueryExecutionError(f"block {name}: HTTP {resp.status}")
                text = await resp.text()
            t1 = time.time()

            def build():
                rows, seen = [], set()
                reader = csv.reader(io.StringIO(text, newline=''))
                next(reader, None)
                for r in reader:            # (br, title) once each
                    if len(r) >= 2 and (r[0], r[1]) not in seen:
                        seen.add((r[0], r[1]))
                        rows.append((r[0], r[1]))
                return SurnameBlock(rows)
            async with self._build_lock:    # one index build at a time (memory)
                block = await asyncio.to_thread(build)
            self._blocks[name] = block
            self._block_rows[0] += block.n
            while self._block_rows[0] > self.config.surname_block_cache_rows and len(self._blocks) > 1:
                _, old = self._blocks.popitem(last=False)
                self._block_rows[0] -= old.n
            logging.info(f"surname block '{name}': {block.n:,} rows in {time.time() - t0:.1f} s "
                         f"(download {t1 - t0:.1f} s, index {time.time() - t1:.1f} s)")
            return block

    async def _execute_query(self, sparql_query: str, query_type: str = "unknown") -> List[Dict]:
        """Execute query with async operations and explicit error handling

        Args:
            sparql_query: The SPARQL query string to execute
            query_type: The type of query being executed (for logging/stats)
        """

        if not sparql_query or not sparql_query.strip():
            raise QueryExecutionError("Empty SPARQL query provided")

        # Identical query already answered in this run: reuse it (no request, no
        # rate-limit token).
        cache = self.query_cache
        if cache is not None:
            cached = cache.get(sparql_query)
            if cached is not None:
                query_logger.debug(f"♻️ Query ({query_type}) served from cache "
                                   f"({len(cached)} results)")
                return cached
            cache.network_queries += 1

        query_preview = sparql_query[:300] + "..." if len(sparql_query) > 300 else sparql_query

        query_logger.debug(f"🔍 EXECUTING SPARQL QUERY ({query_type})")
        query_logger.debug(f"Query:\n{sparql_query}")

        for attempt in range(self.max_retries):
            try:
                await self.rate_limiter.acquire()

                query_logger.debug(f"⏳ Attempt {attempt + 1}/{self.max_retries} ({query_type})")

                # Use POST (not GET) so long queries can't exceed URL-length
                # limits and trip a 414/silent truncation on big titles.
                data = {'query': sparql_query, 'format': 'json'}
                headers = {'Accept': 'application/sparql-results+json'}

                async with self.session.post(self.endpoint, data=data, headers=headers) as response:
                    if response.status == 200:
                        results = await response.json()
                        bindings = results.get('results', {}).get('bindings', [])

                        query_logger.debug(f"✅ Query ({query_type}) returned {len(bindings)} results")

                        # Log first result details if any
                        if bindings:
                            first_result = bindings[0]
                            detail = ", ".join(
                                f"{k}={str(v.get('value', ''))[:80]}"
                                for k, v in first_result.items())
                            query_logger.debug(f"📊 First result: {detail}")

                        if cache is not None:
                            cache.put(sparql_query, bindings)
                        return bindings
                    
                    elif response.status == 429:
                        # QLever also answers 429 when the query hits its time limit
                        body = await response.text()
                        if 'timed out' in body.lower():
                            raise QueryTimeoutError(f"QLever timeout ({query_type}): {body[:150]}",
                                                    query=query_preview, attempt=attempt)
                        # Rate limit error
                        if attempt < self.max_retries - 1:
                            wait_time = await self.rate_limiter.handle_429(attempt)  
                            await asyncio.sleep(wait_time)
                            continue
                        else:
                            raise RateLimitError(
                                f"Rate limit exceeded after {self.max_retries} attempts",
                                query=query_preview,
                                attempt=attempt
                            )
                    
                    elif response.status in (500, 502, 503, 504):
                        # Server error
                        if attempt < self.max_retries - 1:
                            wait_time = (2 ** attempt) + uniform(0, 1)
                            logging.warning(f"⚠️ Server error {response.status}, retrying in {wait_time:.2f}s")
                            await asyncio.sleep(wait_time)
                            continue
                        else:
                            raise ServerError(
                                f"Server error {response.status} after {self.max_retries} attempts",
                                query=query_preview,
                                attempt=attempt
                            )
                    
                    else:
                        # Other error
                        error_text = await response.text()
                        raise QueryExecutionError(f"Query failed with status {response.status}: {error_text[:200]}")

            except asyncio.TimeoutError:
                if attempt < self.max_retries - 1:
                    logging.info(f"⌛ Timeout at attempt {attempt + 1}, retrying...")
                    await asyncio.sleep(2) 
                    continue
                else:
                    raise QueryExecutionError(f"Query timed out after {self.max_retries} attempts")
            
            except aiohttp.ClientError as e:
                logging.error(f"Network error on attempt {attempt + 1}: {e}")
                if attempt < self.max_retries - 1:
                    await asyncio.sleep(2 ** attempt)  
                    continue
                else:
                    raise QueryExecutionError(f"Network error after {self.max_retries} attempts: {e}")
            
            except QueryTimeoutError:
                raise                       # same query, same timeout: no retry

            except Exception as e:
                error_message = str(e)
                error_type = type(e).__name__

                logging.error(
                    f"SPARQL query attempt {attempt + 1}/{self.max_retries} failed: "
                    f"Type={error_type}, Message={error_message}"
                )
                
                if attempt < self.max_retries - 1:
                    await asyncio.sleep(2 ** attempt)  
                    continue
                else:
                    raise QueryExecutionError(f"Query failed after {self.max_retries} attempts: {e}")
        
        raise QueryExecutionError(f"Query failed after {self.max_retries} attempts")


    @staticmethod
    def _esc(s: str) -> str:
        """Comprehensive SPARQL string escaping with validation"""
        if not s:
            return ""
        
        try:
            # Ensure we have a string
            if not isinstance(s, str):
                s = str(s)
            
            # First normalize unicode
            s = unicodedata.normalize("NFC", s)
            
            # 1. Replace control characters with space
            s = s.replace('\n', ' ')
            s = s.replace('\r', ' ')
            s = s.replace('\t', ' ')
            
            # 4. Remove other control characters (0x00-0x1F except those already handled)
            s = re.sub(r'[\x00-\x08\x0B-\x0C\x0E-\x1F]', ' ', s)
            
            # 5. Remove SPARQL problematic characters
            for char in ['<', '>', '{', '}', '|', '^', '`', '\x7f']:
                s = s.replace(char, ' ')
            
            # 6. Normalize whitespace
            s = ' '.join(s.split())
            
            # 7. Validate length (SPARQL has practical limits); before escaping,
            # so the cut cannot fall inside an escape sequence
            if len(s) > 1000:
                logging.info(f"Escaped string very long ({len(s)} chars), truncating")
                s = s[:1000]

            # 8. SPARQL escaping (backslashes and quotes)
            return sparql_quote_escape(s)

        except UnicodeError as e:
            logging.error(f"Unicode error escaping string: {e}")
            # Fallback: aggressive cleaning (still escaped: quotes and backslashes
            # are printable ASCII and used to reach the query raw)
            return sparql_quote_escape(''.join(c for c in str(s) if c.isprintable() and c.isascii())[:1000])
        except Exception as e:
            logging.error(f"Error escaping string '{str(s)[:50]}...': {e}")
            # Last resort fallback
            try:
                return sparql_quote_escape(str(s))
            except Exception:
                return ""
    
    def _extract_year(self, year_str: str) -> Optional[int]:
        """Extract year from string with validation (delegates to module helper)."""
        return extract_year_value(year_str, self.config.year_range)

    def _normalize_title(self, title: str) -> str:
        """Normalize title for fuzzy matching"""
        return normalize_for_fuzzy_title(title)

    def build_sparql_query(self, reference: Reference, query_type: str, use_doi: bool = True) -> Optional[str]:
            """Build SPARQL query with comprehensive input validation AND full optional data retrieval for scoring"""

            query_logger.debug(f"🔨 BUILDING SPARQL QUERY: {query_type}")

            # Shared SPARQL prefixes
            PREFIXES = """
                PREFIX datacite: <http://purl.org/spar/datacite/>
                PREFIX dcterms: <http://purl.org/dc/terms/>
                PREFIX literal: <http://www.essepuntato.it/2010/06/literalreification/>
                PREFIX prism: <http://prismstandard.org/namespaces/basic/2.0/>
                PREFIX pro: <http://purl.org/spar/pro/>
                PREFIX foaf: <http://xmlns.com/foaf/0.1/>
                PREFIX frbr: <http://purl.org/vocab/frbr/core#>
                PREFIX fabio: <http://purl.org/spar/fabio/>
            """
            
            # Standard SELECT for all queries
            SELECT_ALL = "SELECT DISTINCT ?br ?title ?pub_date ?doi ?author_name ?volume_num ?start_page ?end_page"

            # Standard OPTIONAL blocks
            OPTIONAL_TITLE = "OPTIONAL { ?br dcterms:title ?title . }"
            OPTIONAL_PUB_DATE = "OPTIONAL { ?br prism:publicationDate ?publicationDate . BIND(STR(?publicationDate) AS ?pub_date) }"
            OPTIONAL_DOI = """
                OPTIONAL {
                    ?br datacite:hasIdentifier ?doi_id .
                    ?doi_id datacite:usesIdentifierScheme datacite:doi ;
                            literal:hasLiteralValue ?doi .
                }"""
            # OPTIONAL_AUTHOR needs the escaped surname: it is built in STEP 3.
            OPTIONAL_VOLUME = """
                OPTIONAL {
                    ?br frbr:partOf ?issue .
                    ?issue frbr:partOf ?volume .
                    ?volume fabio:hasSequenceIdentifier ?volume_num .
                }"""
            OPTIONAL_PAGES = """
                OPTIONAL {
                    ?br frbr:embodiment ?embodiment .
                    OPTIONAL { ?br frbr:embodiment ?embodiment . ?embodiment prism:startingPage ?start_page . }
                    OPTIONAL { ?br frbr:embodiment ?embodiment . ?embodiment prism:endingPage ?end_page . }
                }"""

            # STEP 1: Year validation
            year_int = self._extract_year(reference.year)
            
            # STEP 2: Mandatory fields validation
            if query_type == "year_and_doi":
                if not reference.doi or not use_doi:
                    logging.info(f"❌ SKIP: Missing DOI for year_and_doi")
                    return None
                if not year_int:
                    logging.info(f"❌ SKIP: Missing/invalid year for year_and_doi")
                    return None
                    
            elif query_type == "doi_title": 
                if not reference.doi or not use_doi:
                    logging.info(f"❌ SKIP: Missing DOI for doi_title")
                    return None
                if not reference.get_main_title():
                    logging.info(f"❌ SKIP: Missing title for doi_title")
                    return None
                    
            elif query_type == "author_title":
                if not reference.get_main_title():
                    logging.info(f"❌ SKIP: Missing title for author_title")
                    return None
                if not reference.first_author_lastname:
                    logging.info(f"❌ SKIP: Missing author for author_title")
                    return None
                    
            elif query_type == "year_volume_page":
                if not year_int:
                    logging.info(f"❌ SKIP: Missing/invalid year for year_volume_page")
                    return None
                if not reference.volume:
                    logging.info(f"❌ SKIP: Missing volume for year_volume_page")
                    return None
                if not reference.first_page:
                    logging.info(f"❌ SKIP: Missing page for year_volume_page")
                    return None
                
            elif query_type == "year_author_page":
                if not year_int:
                    logging.info(f"❌ SKIP: Missing/invalid year for year_author_page")
                    return None
                if not reference.first_author_lastname:
                    logging.info(f"❌ SKIP: Missing author for year_author_page")
                    return None
                if not reference.first_page:
                    logging.info(f"❌ SKIP: Missing page for year_author_page")
                    return None
                
            elif query_type == "year_author_volume":
                if not year_int:
                    logging.info(f"❌ SKIP: Missing/invalid year for year_author_volume")
                    return None
                if not reference.first_author_lastname:
                    logging.info(f"❌ SKIP: Missing author for year_author_volume")
                    return None
                if not reference.volume:
                    logging.info(f"❌ SKIP: Missing volume for year_author_volume")
                    return None            
            else:
                logging.info(f"❌ Unknown query_type: {query_type}")
                return None
            
            if (query_type in ('author_title', 'year_author_page', 'year_author_volume')
                    and getattr(self.config, 'skip_initial_surnames', False)
                    and is_initial_surname(reference.first_author_lastname)):
                logging.info(f"❌ SKIP: surname is an initial ({reference.first_author_lastname}) for {query_type}")
                return None

            # STEP 3: Escaping
            e = self._esc
            
            title = reference.get_main_title()
            if title and len(title) > 500:
                logging.info(f"Title too long ({len(title)} chars), truncating")
                title = title[:500]
            
            fam_esc = e(reference.first_author_lastname)
            fam_values = " ".join(f'"{e(v)}"^^<http://www.w3.org/2001/XMLSchema#string>'
                                  for v in surname_variants(reference.first_author_lastname))
            vol_esc = e(reference.volume)
            page_esc = e(reference.first_page)
            doi_esc = e(reference.doi) if use_doi else ""

            # Works whose author (any position) has one of the surnames in ?author_name:
            # the three-triple chain, or the same pairs read from a materialized view.
            xs = '^^<http://www.w3.org/2001/XMLSchema#string>'
            view = getattr(self.config, 'author_view', '')
            title_view = getattr(self.config, 'author_title_view', '')
            if view or title_view or getattr(self.config, 'author_page_view', ''):
                PREFIXES += "PREFIX view: <https://qlever.cs.uni-freiburg.de/materializedView/>\n"

            def by_name(v_name: str, cols: str) -> str:
                """The rows of a view whose first column is the surname, one branch per
                variant with the surname as a constant: QLever jumps straight to a block
                only when the fixed columns are a prefix, and a surname joined from VALUES
                is not fixed (with a constant page after it, the whole view was scanned)."""
                return '\n                    UNION\n                    '.join(
                    f'{{ SERVICE view:{v_name} {{ [ view:column-name "{e(s)}"{xs} ; {cols} ] }} '
                    f'BIND("{e(s)}"{xs} AS ?author_name) }}'
                    for s in surname_variants(reference.first_author_lastname))

            if view:
                AUTHOR_BR = by_name(view, 'view:column-br ?br')
            else:
                AUTHOR_BR = """?first_author foaf:familyName ?author_name .
                    ?role pro:isHeldBy ?first_author .
                    ?br pro:isDocumentContextFor ?role ."""
            # ... and their titles (author_title): the same pairs plus each title from a
            # (name, br, title) view, so the REGEX runs on the surname's block, no title join
            AUTHOR_BR_TITLE = (by_name(title_view, 'view:column-br ?br ; view:column-title ?title') if title_view
                               else f"{AUTHOR_BR}\n                    ?br dcterms:title ?title .")
            # Works in a volume with that number (?br in an issue of it), and those with
            # that starting page on an embodiment too: the chains, or the same rows read
            # from (vol, br) and (vol, page, br, embodiment) views.
            vol_view = getattr(self.config, 'volume_view', '')
            vp_view = getattr(self.config, 'volume_page_view', '')
            if (vol_view or vp_view) and 'PREFIX view:' not in PREFIXES:
                PREFIXES += "PREFIX view: <https://qlever.cs.uni-freiburg.de/materializedView/>\n"
            VOLUME_BR = (f'SERVICE view:{vol_view} {{ [ view:column-vol "{vol_esc}"{xs} ; view:column-br ?br ] }}'
                         if vol_view else
                         f"""?volume fabio:hasSequenceIdentifier "{vol_esc}"{xs} .
                        ?issue frbr:partOf ?volume .
                        ?br frbr:partOf ?issue .""")
            VOLUME_PAGE_BR = (f'SERVICE view:{vp_view} {{ [ view:column-vol "{vol_esc}"{xs} ; '
                              f'view:column-page "{page_esc}"{xs} ; view:column-br ?br ; '
                              f'view:column-embodiment ?embodiment ] }}' if vp_view else
                              f"""?volume fabio:hasSequenceIdentifier "{vol_esc}"{xs} .
                    ?issue frbr:partOf ?volume .
                    ?br frbr:partOf ?issue .

                    ?br frbr:embodiment ?embodiment .
                    ?embodiment prism:startingPage "{page_esc}"{xs} .""")

            # In OCDM the bibliographic resource is the document context of the
            # role (?br pro:isDocumentContextFor ?role). The block used to walk
            # it the other way round, so it never bound and ?author_name was
            # always empty in year_and_doi, doi_title and year_volume_page.
            # Only the reference's own surname is asked for: one row per
            # candidate instead of one per author.
            OPTIONAL_AUTHOR = f"""
                OPTIONAL {{
                    VALUES ?author_name {{ {fam_values} }}
                    ?author foaf:familyName ?author_name .
                    ?role pro:isHeldBy ?author ;
                          pro:withRole pro:author .
                    ?br pro:isDocumentContextFor ?role .
                }}""" if fam_esc else ""

            # Title pattern: take the first 4 significant words and regex-escape
            # each so metacharacters inside a title (parentheses, +, ., …) are
            # matched literally. The ".*" we insert between words stays a
            # wildcard; the whole pattern is then SPARQL-escaped for the literal.
            title_words = [w for w in (title or "").split()[:4] if len(w) > 3]
            if not title_words:
                # The first 4 words are all short ("The use of GIS in ..."): an
                # empty pattern matches EVERY title, so author_title returned all
                # the works of that author, up to Virtuoso's 50,000-row cap
                # (truncated). Fall back to the first long word of the title.
                title_words = [w for w in (title or "").split() if len(w) > 3][:1]
            title_pattern = e(".*".join(escape_regex_literal(word) for word in title_words))
            if query_type in ("author_title", "doi_title") and not title_pattern:
                logging.info(f"❌ SKIP: no usable word in the title for {query_type}")
                return None

            # Query building

            if query_type == "year_and_doi":
                year_prev = max(year_int - 1, DEFAULT_YEAR_RANGE[0])
                year_next = min(year_int + 1, DEFAULT_YEAR_RANGE[1])
                
                return f"""
                {PREFIXES}
                {SELECT_ALL}
                WHERE {{
                    
                    ?doi_id literal:hasLiteralValue "{doi_esc}"^^<http://www.w3.org/2001/XMLSchema#string> .
                    ?doi_id datacite:usesIdentifierScheme datacite:doi .
                    ?br datacite:hasIdentifier ?doi_id .
                    BIND("{doi_esc}" AS ?doi)
                    
                    ?br prism:publicationDate ?publicationDate .
                    BIND(STR(?publicationDate) AS ?pub_date)
                    FILTER(
                        STRSTARTS(?pub_date, "{year_int}") ||
                        STRSTARTS(?pub_date, "{year_prev}") ||
                        STRSTARTS(?pub_date, "{year_next}")
                    )
                    
                    {OPTIONAL_TITLE}
                    {OPTIONAL_AUTHOR}
                    {OPTIONAL_VOLUME}
                    {OPTIONAL_PAGES}
                }}
                """

            elif query_type == "doi_title":
                return f"""
                {PREFIXES}
                {SELECT_ALL}
                WHERE {{
                    ?doi_id literal:hasLiteralValue "{doi_esc}"^^<http://www.w3.org/2001/XMLSchema#string> .
                    ?doi_id datacite:usesIdentifierScheme datacite:doi .
                    ?br datacite:hasIdentifier ?doi_id .
                    BIND("{doi_esc}" AS ?doi)

                    ?br dcterms:title ?title .
                    FILTER(REGEX(?title, "{title_pattern}", "i"))
                    
                    {OPTIONAL_PUB_DATE}
                    {OPTIONAL_AUTHOR}
                    {OPTIONAL_VOLUME}
                    {OPTIONAL_PAGES}
                }}
                """

            elif query_type == "author_title":
                return f"""
                {PREFIXES}
                {SELECT_ALL}
                WHERE {{
                    
                    VALUES ?author_name {{ {fam_values} }}
                    {AUTHOR_BR_TITLE}
                    ?br prism:publicationDate ?publicationDate .
                    BIND(STR(?publicationDate) AS ?pub_date)

                    FILTER(REGEX(?title, "{title_pattern}", "i"))
                    
                    
                    {OPTIONAL_DOI}
                    {OPTIONAL_VOLUME}
                    {OPTIONAL_PAGES}
                }}
                """

            elif query_type == "year_volume_page":
                year_prev = max(year_int - 1, DEFAULT_YEAR_RANGE[0])
                year_next = min(year_int + 1, DEFAULT_YEAR_RANGE[1])
                
                # Shaped for QLever (same results as the plain form): the page
                # is a constant triple, not FILTER(STR(?start_page) = ...) —
                # every prism:startingPage in Meta is an xsd:string, so the two
                # are equivalent, but only the triple uses the index (>300 s
                # -> 1 s) — and the constant BINDs go last, because a BIND in
                # the middle fixes the evaluation order.
                return f"""
                {PREFIXES}
                {SELECT_ALL}
                WHERE {{

                    {VOLUME_PAGE_BR}

                    ?br prism:publicationDate ?publicationDate .
                    BIND(STR(?publicationDate) AS ?pub_date)
                    FILTER(
                        STRSTARTS(?pub_date, "{year_int}") ||
                        STRSTARTS(?pub_date, "{year_prev}") ||
                        STRSTARTS(?pub_date, "{year_next}")
                    )

                    OPTIONAL {{ ?br dcterms:title ?title . }}
                    OPTIONAL {{ ?br frbr:embodiment ?embodiment . ?embodiment prism:endingPage ?end_page . }}
                    {OPTIONAL_DOI}
                    {OPTIONAL_AUTHOR}
                    BIND("{vol_esc}" AS ?volume_num)
                    BIND("{page_esc}" AS ?start_page)
                }}
                """

            elif query_type == "year_author_page":
                year_prev = max(year_int - 1, DEFAULT_YEAR_RANGE[0])
                year_next = min(year_int + 1, DEFAULT_YEAR_RANGE[1])
                # Shaped for QLever (same results as the plain FILTER on the
                # page): the exact page is a constant triple, the ranges
                # ("123-130") a branch of their own; each branch carries the
                # author pattern because QLever evaluates a UNION branch on its
                # own. Measured on 8 common surnames: 1.3-5x faster, same candidates.
                author_emb = f"""
                        VALUES ?author_name {{ {fam_values} }}
                        {AUTHOR_BR}
                        ?br frbr:embodiment ?embodiment ."""
                # the same author + embodiment + starting page rows, read from a
                # (name, page, br, embodiment) view: the exact page is a direct
                # lookup, the ranges scan only the surname's block
                ap_view = getattr(self.config, 'author_page_view', '')
                if ap_view:
                    ap = lambda page: by_name(ap_view, f'view:column-page {page} ; view:column-br ?br ; '
                                                       f'view:column-embodiment ?embodiment')
                    exact = ap(f'"{page_esc}"{xs}')
                    ranged = ap('?start_page')
                else:
                    exact = f"""{author_emb}
                        ?embodiment prism:startingPage "{page_esc}"^^<http://www.w3.org/2001/XMLSchema#string> ."""
                    ranged = f"""{author_emb}
                        ?embodiment prism:startingPage ?start_page ."""

                return f"""
                {PREFIXES}
                {SELECT_ALL}
                WHERE {{
                    {{ SELECT * WHERE {{ {exact}
                        BIND("{page_esc}" AS ?start_page) }} }}
                    UNION
                    {{ SELECT * WHERE {{ {ranged}
                        FILTER(CONTAINS(STR(?start_page), "{page_esc}-") || CONTAINS(STR(?start_page), "-{page_esc}")) }} }}

                    ?br prism:publicationDate ?publicationDate .
                    BIND(STR(?publicationDate) AS ?pub_date)
                    FILTER(
                        STRSTARTS(?pub_date, "{year_int}") ||
                        STRSTARTS(?pub_date, "{year_prev}") ||
                        STRSTARTS(?pub_date, "{year_next}")
                    )
                                        
                    OPTIONAL {{ ?br dcterms:title ?title . }}
                    OPTIONAL {{ ?br frbr:embodiment ?embodiment . ?embodiment prism:endingPage ?end_page . }}
                    {OPTIONAL_DOI}
                    {OPTIONAL_VOLUME}
                }}
                """
            elif query_type == "year_author_volume":                
                year_prev = max(year_int - 1, DEFAULT_YEAR_RANGE[0])
                year_next = min(year_int + 1, DEFAULT_YEAR_RANGE[1])
                
                # Shaped for QLever (same results as the plain form): author and
                # volume in a subquery before the year filter, constant BINDs
                # last; the plain form timed out for a common surname (~1.3M
                # works for "Huang"), this takes ~2 s. Measured: the same shape
                # makes year_author_page slower (1 s -> 45 s), so it is not used there.
                return f"""
                {PREFIXES}
                {SELECT_ALL}
                WHERE {{
                    {{ SELECT DISTINCT ?br ?author_name WHERE {{
                        VALUES ?author_name {{ {fam_values} }}
                        {AUTHOR_BR}
                        {VOLUME_BR}
                    }} }}

                    ?br prism:publicationDate ?publicationDate .
                    BIND(STR(?publicationDate) AS ?pub_date)
                    FILTER(
                        STRSTARTS(?pub_date, "{year_int}") ||
                        STRSTARTS(?pub_date, "{year_prev}") ||
                        STRSTARTS(?pub_date, "{year_next}")
                    )
                    
                    {OPTIONAL_TITLE}
                    {OPTIONAL_DOI}
                    {OPTIONAL_PAGES}
                    BIND("{vol_esc}" AS ?volume_num)
                }}
                """

            logging.info(f"Unknown or unsupported query_type: {query_type}")
            return None

    def calculate_matching_score(self, reference: Reference, result: Dict) -> int:
        """
        Calculate the metadata-overlap score between a reference and a candidate.

        Weights come from ``self.config`` (single source of truth). The verbose
        per-field narration is logged at DEBUG to ``refmatch.scores`` so the
        console stays readable on large runs.

        NOTE on interpretation: several SPARQL queries already *filter* on an
        exact field (author surname, volume, DOI) and BIND that value back into
        the result, so the corresponding points here are effectively awarded for
        the field the query matched on rather than independently corroborated.
        The score therefore partly reflects *which* query succeeded; keep this in
        mind when reading per-field match rates in the report.
        """
        cfg = self.config
        score = 0
        score_breakdown = []
        slog = score_logger

        slog.debug("🎯 CALCULATING MATCH SCORE")

        try:
            # DOI SCORING
            if reference.doi and 'doi' in result:
                ref_doi = reference.doi.lower().strip()
                result_doi = result['doi']['value'].lower().strip()
                if ref_doi == result_doi:
                    score += cfg.doi_exact_score
                    score_breakdown.append(f"DOI match: +{cfg.doi_exact_score}")
                    slog.debug(f"📎 DOI: EXACT MATCH → +{cfg.doi_exact_score}")

            # AUTHOR SCORING (tolerant, see author_names_match)
            if reference.first_author_lastname and 'author_name' in result:
                try:
                    result_author = result['author_name']['value']
                    ref_author = reference.first_author_lastname
                    author_logger.debug(
                        f"👤 AUTHOR: ref='{ref_author}' vs result='{result_author}'")
                    if author_names_match(ref_author, result_author):
                        score += cfg.author_exact_match_score
                        score_breakdown.append(f"Author exact match: +{cfg.author_exact_match_score}")
                        author_logger.debug(f"  ✅ EXACT MATCH → +{cfg.author_exact_match_score}")
                    else:
                        score_breakdown.append("Author mismatch: +0")
                except Exception as e:
                    slog.debug(f"  ⚠️ Error in author matching: {e}")

            # YEAR SCORING
            if reference.year and 'pub_date' in result:
                record_year_int = self._extract_year(reference.year)
                if record_year_int is not None:
                    try:
                        result_year = int(result['pub_date']['value'][:4])
                        slog.debug(f"📅 YEAR: ref={record_year_int} vs result={result_year}")
                        if record_year_int == result_year:
                            score += cfg.year_exact_score
                            score_breakdown.append(f"Year exact: +{cfg.year_exact_score}")
                        elif abs(record_year_int - result_year) == 1:
                            score += cfg.year_adjacent_score
                            score_breakdown.append(f"Year adjacent: +{cfg.year_adjacent_score}")
                        else:
                            score_breakdown.append("Year mismatch: +0")
                    except (ValueError, IndexError) as e:
                        slog.debug(f"  ⚠️ Year parsing error: {e}")

            # TITLE SCORING
            if 'title' in result:
                result_title = self._normalize_title(result['title']['value'])
                titles_to_check = [
                    reference.article_title,
                    reference.volume_title,
                    reference.journal_title,
                ]

                best_title_score = 0
                best_title_match = None
                for title in titles_to_check:
                    if not title:
                        continue
                    record_title = self._normalize_title(title)
                    if record_title == result_title:
                        title_score = 100
                    else:
                        title_score = max(
                            fuzz.ratio(record_title, result_title),
                            fuzz.partial_ratio(record_title, result_title) if cfg.title_partial_ratio else 0,
                            fuzz.token_sort_ratio(record_title, result_title),
                            fuzz.token_set_ratio(record_title, result_title),
                        )
                    if title_score > best_title_score:
                        best_title_score = title_score
                        best_title_match = title

                slog.debug(f"📰 TITLE best score: {best_title_score} "
                           f"from '{(best_title_match or 'N/A')[:40]}'")

                # Map the fuzzy score to configured tiers (strict '>' as before).
                title_tiers = [
                    (95, cfg.title_95_score),
                    (90, cfg.title_90_score),
                    (85, cfg.title_85_score),
                    (80, cfg.title_80_score),
                    (75, cfg.title_75_score),
                ]
                if best_title_score == 100:
                    score += cfg.title_exact_score
                    score_breakdown.append(f"Title exact (100): +{cfg.title_exact_score}")
                else:
                    for cutoff, points in title_tiers:
                        if best_title_score > cutoff:
                            score += points
                            score_breakdown.append(f"Title {cutoff}+ ({best_title_score}): +{points}")
                            break
                    else:
                        score_breakdown.append(f"Title too low ({best_title_score}): +0")

            # VOLUME SCORING
            if reference.volume and 'volume_num' in result:
                if reference.volume == result['volume_num']['value']:
                    score += cfg.volume_match_score
                    score_breakdown.append(f"Volume match: +{cfg.volume_match_score}")
                else:
                    score_breakdown.append("Volume mismatch: +0")

            # PAGE SCORING
            if reference.first_page and 'start_page' in result:
                ref_page = reference.first_page.lstrip('0')
                result_page = result['start_page']['value'].lstrip('0')
                if ref_page == result_page:
                    score += cfg.page_match_score
                    score_breakdown.append(f"Page match: +{cfg.page_match_score}")
                else:
                    score_breakdown.append("Page mismatch: +0")

            slog.debug(f"📊 SCORE BREAKDOWN: {'; '.join(score_breakdown)} → TOTAL {score}")

        except Exception as e:
            logging.error(f"⚠️ Error calculating matching score: {e}")
            logging.error(traceback.format_exc())

        return score

    def _normalize_author_name(self, name: str) -> str:
        """Normalize author name for exact matching (delegates to module helper)."""
        return normalize_author_name(name)

class ReferenceProcessor:
    """Processor with async matcher handling"""

    def __init__(self, use_grobid: bool = False, grobid_config: Optional[str] = None,
                 endpoint: str = None, config: MatcherConfig = None,
                 validate_output: bool = False):
        self.matcher_endpoint = endpoint or DEFAULT_SPARQL_ENDPOINT
        self.matcher_config = config or DEFAULT_CONFIG
        # One cache and one rate limiter for the whole run, shared by every
        # matcher: --rate-limit is then the real rate of the process, whatever
        # the number of files, the pause between them or --batch-size.
        self.query_cache = QueryCache(max_entries=self.matcher_config.query_cache_size)
        self._rate_limiter = None  # created on first use, see rate_limiter
        # Re-process a file whose output CSV/stats look empty (see
        # process_file_with_retry). Off by default: a work with 0 references or
        # 0 matches legitimately produces a header-only CSV and would be redone.
        self.validate_output = validate_output

        self.use_grobid = use_grobid
        self.grobid_config = grobid_config
        
        # Validate Grobid availability at init time
        if self.use_grobid:
            try:
                # Test initialization
                _ = GrobidProcessor(grobid_config)  
            except (FileNotFoundError, RuntimeError) as e:
                logging.error(f"Failed to initialize Grobid: {e}")
                self.use_grobid = False
        self.grobid_fallback_count = 0
        self._count_lock = asyncio.Lock()  
        
    def _extract_author(self, ref_data: dict) -> str:
        """Extract first author lastname"""
        author_lastname = ""
        if ref_data.get('author'):
            authors = ref_data['author']
            
            if isinstance(authors, str):
                author_str = authors.strip()
                author_lastname = author_str.split(',')[0].strip() if ',' in author_str else \
                                author_str.split()[-1].strip() if author_str else ""
            
            elif isinstance(authors, list) and authors:
                first = authors[0]
                if isinstance(first, dict):
                    author_lastname = (first.get('family') or 
                                    first.get('family-name') or 
                                    first.get('name', '').split(',')[0].strip())
                elif isinstance(first, str):
                    author_lastname = first.split(',')[0].strip()
        
        return author_lastname.strip()

    def _extract_title(self, ref_data: dict) -> str:
        """Extract article title"""
        title = ref_data.get('article-title', '')
        if not title and 'title' in ref_data:
            title_data = ref_data['title']
            title = title_data[0] if isinstance(title_data, list) and title_data else \
                    title_data if isinstance(title_data, str) else ""
        return title

    def _extract_year_from_data(self, ref_data: dict) -> str:
        """Extract year"""
        year = ref_data.get('year', '')
        if not year and 'issued' in ref_data:
            try:
                date_parts = ref_data['issued'].get('date-parts', [])
                year = str(date_parts[0][0]) if date_parts and date_parts[0] else ""
            except (KeyError, IndexError, TypeError):
                pass
        return year

    def _extract_page(self, ref_data: dict) -> str:
        """Extract first page"""
        page = ref_data.get('first-page', '')
        if not page and 'page' in ref_data:
            page_str = ref_data['page']
            page = page_str.split('-')[0].strip() if isinstance(page_str, str) else ""
        return page
    @staticmethod
    def _normalize_author_name(name: str) -> str:
        """Normalize author name for exact matching (delegates to module helper)."""
        return normalize_author_name(name)

    @staticmethod
    def _normalize_title(title: str) -> str:
        """Normalize title for fuzzy matching."""
        return normalize_for_fuzzy_title(title)

    @staticmethod
    def _extract_year(year_str: str) -> Optional[int]:
        """Extract year from string with validation (delegates to module helper)."""
        return extract_year_value(year_str)

    @property
    def grobid_processor(self):
        """Get Grobid processor instance"""
        if not self.use_grobid:
            return None
        
        if not hasattr(self, '_grobid_instance'):
            try:
                self._grobid_instance = GrobidProcessor(self.grobid_config)
            except (FileNotFoundError, RuntimeError) as e:
                logging.error(f"Failed to initialize Grobid: {e}")
                return None
        
        return self._grobid_instance
    
    @property
    def rate_limiter(self) -> "ImprovedRateLimiter":
        """The run-wide limiter, created lazily so that its asyncio primitives
        are born inside the running event loop (required on Python 3.9 when the
        processor itself is built outside it, e.g. batch_process_with_recovery)."""
        if self._rate_limiter is None:
            self._rate_limiter = ImprovedRateLimiter(
                requests_per_second=self.matcher_config.requests_per_second,
                burst_size=self.matcher_config.burst_size)
        return self._rate_limiter

    @asynccontextmanager
    async def _acquire_matcher(self, matcher: Optional["OpenCitationsMatcherThreadSafe"] = None):
        """Yield a shared matcher (lifecycle owned by the caller) or a fresh one.

        Sharing one matcher across all references is what makes the rate limiter
        and HTTP connection pool actually global. Creating a matcher per
        reference (the previous behaviour) gave every reference its own token
        bucket, so the real request rate was ``rate_limit * concurrency`` and
        connection pooling was rebuilt and torn down for each reference.
        """
        if matcher is not None:
            yield matcher
            return
        async with OpenCitationsMatcherThreadSafe(
            endpoint=self.matcher_endpoint,
            config=self.matcher_config,
            query_cache=self.query_cache,
            rate_limiter=self.rate_limiter,
        ) as own:
            yield own

    async def process_reference(self, ref: Reference,
                                matcher: "OpenCitationsMatcherThreadSafe" = None,
                                threshold: int = 26, use_doi: bool = True,
                                stats: Dict = None, stats_lock: asyncio.Lock = None) -> Optional[Dict]:
        """
        Process reference with async operations and optional stats tracking

        Args:
            ref: Reference object to process
            matcher: Shared OpenCitationsMatcherThreadSafe for the run. If None a
                temporary one is created (handy for ad-hoc/single calls).
            threshold: Minimum score threshold for a match
            use_doi: Whether to use DOI in queries
            stats: Optional stats dict for tracking field contributions

        Returns:
            Optional[Dict]: Match result or None
        """
        async with self._acquire_matcher(matcher) as matcher:
            try:
                # Create working copy
                processed_ref = Reference(**{k: v for k, v in ref.__dict__.items()})
                
                # Normalize (DOI will be handled in query building)
                processed_ref = normalize_reference_safe(processed_ref)

                queries_run = 0
                queries_failed = 0

                # Lowest score any pass can still accept (0.9 x threshold by default).
                cfg0 = self.matcher_config
                min_accept = threshold * min(
                    cfg0.threshold_adjustment if cfg0.enable_threshold_adjustment else 1.0,
                    cfg0.no_year_threshold_factor)

                def points_without_title(r: Reference, c: MatcherConfig) -> int:
                    """Most points a candidate can get from everything but the title."""
                    return ((c.doi_exact_score if r.doi else 0)
                            + (c.author_exact_match_score if r.first_author_lastname else 0)
                            + (c.year_exact_score if r.year else 0)
                            + (c.volume_match_score if r.volume else 0)
                            + (c.page_match_score if r.first_page else 0))

                async def run_sparql_matching_loop(reference_obj: Reference, stop_threshold: int, use_doi: bool = True) -> Tuple[Optional[Dict], int]:
                    nonlocal queries_run, queries_failed

                    best_score = 0
                    best_match = None
                    query_types = []

                    skip = matcher.config.skip_unreachable
                    base = points_without_title(reference_obj, matcher.config)
                    has_title = any((reference_obj.article_title, reference_obj.volume_title,
                                     reference_obj.journal_title))
                    if skip and base + (matcher.config.title_exact_score if has_title else 0) < min_accept:
                        query_logger.debug(f"⏭️ pass skipped: at most {base} points < {min_accept}")
                        return None, 0

                    def keep(iri, titles, dois=None):   # can this candidate still reach the threshold?
                        t = max((matcher.calculate_matching_score(reference_obj, {'title': {'value': x}})
                                 for x in titles), default=0)
                        b = base
                        if dois is not None and reference_obj.doi:
                            # the 15 DOI points only if the candidate has that very DOI
                            # (same comparison as calculate_matching_score)
                            rd = reference_obj.doi.lower().strip()
                            if not any(d.lower().strip() == rd for d in dois):
                                b -= matcher.config.doi_exact_score
                        return b + t >= min_accept

                    def stop(rows):          # the loop below would already stop here
                        return any(matcher.calculate_matching_score(reference_obj, r) >= stop_threshold
                                   for r in rows)

                    if reference_obj.doi and use_doi:
                        query_types.extend(["year_and_doi", "doi_title"])

                    query_types.extend([
                        "author_title",
                        "year_author_page",
                        "year_volume_page",
                        "year_author_volume"
                    ])

                    query_logger.debug(
                        f"🔄 MATCHING LOOP (stop_threshold={stop_threshold}, "
                        f"use_doi={use_doi}, has_doi={bool(reference_obj.doi)}): "
                        f"{' → '.join(query_types)}")

                    for idx, query_type in enumerate(query_types, 1):
                        query_logger.debug(f"Query {idx}/{len(query_types)}: {query_type}")

                        try:
                            query = matcher.build_sparql_query(reference_obj, query_type, use_doi)
                            if not query:
                                query_logger.debug(f"⚠️ Query {query_type} SKIPPED (missing fields)")
                                continue

                            queries_run += 1
                            results = await matcher.query_opencitations(
                                query, query_type,
                                keep=keep if skip else None, stop=stop if skip else None)

                            if not results:
                                query_logger.debug(f"ℹ️ Query {query_type} returned 0 results")
                                continue

                            for result in results:
                                score = matcher.calculate_matching_score(reference_obj, result)
                                if score > best_score:
                                    best_score = score
                                    best_match = result
                                    best_match["score"] = score
                                    best_match["query_type"] = query_type

                                # Early stop
                                if best_score >= stop_threshold:
                                    score_logger.debug(
                                        f"🎉 EARLY STOP: score {best_score} ≥ {stop_threshold} "
                                        f"({query_type}, DOI={result.get('doi', {}).get('value', 'N/A')})")
                                    return best_match, best_score

                        except (RateLimitError, ServerError) as e:
                            logging.error(f"❌ FATAL ERROR in {query_type}: {e}")
                            raise
                        except QueryExecutionError as e:
                            # lost query: its candidates are missing -> counted in
                            # 'queries_failed', so the reference can be processed again
                            queries_failed += 1
                            logging.warning(f"⚠️ query lost ({query_type}, {type(e).__name__}) for "
                                            f"'{reference_obj.first_author_lastname}' / "
                                            f"'{(reference_obj.article_title or '')[:60]}': {str(e)[:120]}")
                            continue
                        except Exception as e:
                            query_logger.debug(f"⚠️ Unexpected error in {query_type}: {e}")
                            query_logger.debug(traceback.format_exc())
                            continue

                    score_logger.debug(
                        f"🏁 LOOP COMPLETE: best_score={best_score}, "
                        f"match={'found' if best_match else 'none'}")
                    return best_match, best_score
            
                # Initialize ALL variables at the start
                best_match2, best_score2 = None, 0
                best_match3, best_score3 = None, 0
                
                # First attempt
                best_match, best_score = await run_sparql_matching_loop(processed_ref, threshold, use_doi=use_doi)

                # Apply threshold adjustment (config-controlled; see MatcherConfig)
                cfg = self.matcher_config
                adjusted_threshold = apply_threshold_adjustment(
                    best_score, threshold,
                    adjustment_factor=cfg.threshold_adjustment,
                    enabled=cfg.enable_threshold_adjustment)

                if best_score >= adjusted_threshold:
                    logging.debug(
                        f"Match found with SPARQL (score: {best_score}, "
                        f"threshold: {adjusted_threshold}{' (adjusted)' if adjusted_threshold < threshold else ''})"
                    )
                    return best_match

                # Grobid fallback (if enabled and unstructured text available)
                grobid_called = False        # GROBID was actually invoked
                grobid_fields = ""           # what it gave back, whatever the outcome
                if self.use_grobid and self.grobid_processor and processed_ref.unstructured:
                    grobid_called = True
                    logging.debug(f"🔧 GROBID FALLBACK ATTEMPT on: "
                                  f"'{processed_ref.unstructured[:150]}...'")

                    try:
                        # blocking HTTP: in a thread, or every reference in flight would
                        # wait for GROBID too (the event loop stopped for each call)
                        grobid_ref = await asyncio.to_thread(
                            self.grobid_processor.process_unstructured_reference, processed_ref.unstructured)
                        
                        if grobid_ref:
                            # Increment global counter
                            async with self._count_lock:
                                self.grobid_fallback_count += 1

                            if stats and stats_lock:
                                async with stats_lock:
                                    stats['grobid_fallbacks'] += 1

                            logging.debug(
                                f"✅ Grobid extracted: year={grobid_ref.year or '-'}, "
                                f"author={grobid_ref.first_author_lastname or '-'}, "
                                f"title='{(grobid_ref.article_title or '')[:50]}'")

                            # which fields came back: tells apart "GROBID gave
                            # nothing" from "gave something that did not match"
                            grobid_fields = "|".join(
                                n for n, v in (('year', grobid_ref.year),
                                               ('author', grobid_ref.first_author_lastname),
                                               ('title', grobid_ref.article_title),
                                               ('volume', grobid_ref.volume),
                                               ('page', grobid_ref.first_page),
                                               ('doi', grobid_ref.doi)) if v) or "nessuno"

                            # Validate year before merging
                            if grobid_ref.year:
                                try:
                                    year_int = int(grobid_ref.year)
                                    current_year = datetime.now().year
                                    if year_int < 1700 or year_int > current_year + 1:
                                        logging.debug(f"⚠️ Grobid suspicious year: {year_int}")
                                except ValueError:
                                    logging.debug(f"⚠️ Grobid invalid year format: '{grobid_ref.year}'")

                            self._merge_reference_data(processed_ref, grobid_ref, use_doi)

                            best_match2, best_score2 = await run_sparql_matching_loop(processed_ref, threshold, use_doi=use_doi)

                            adjusted_threshold2 = apply_threshold_adjustment(
                                best_score2, threshold,
                                adjustment_factor=cfg.threshold_adjustment,
                                enabled=cfg.enable_threshold_adjustment)

                            if best_score2 >= adjusted_threshold2:
                                if stats and stats_lock:
                                    async with stats_lock:
                                        stats['grobid_successes'] += 1
                                logging.debug(
                                    f"Match found after Grobid enrichment (score: {best_score2}, "
                                    f"threshold: {adjusted_threshold2}{' (adjusted)' if adjusted_threshold2 < threshold else ''})"
                                )
                                return best_match2

                        else:
                            logging.debug("⚠️ Grobid failed to extract reference")

                    except Exception as e:
                        logging.debug(f"⚠️ Grobid processing error: {e}")
                else:
                    # Explain why Grobid was NOT used (debug only)
                    reasons = []
                    if not self.use_grobid:
                        reasons.append("Grobid not enabled (use --use-grobid flag)")
                    if not self.grobid_processor:
                        reasons.append("Grobid processor failed to initialize")
                    if not processed_ref.unstructured:
                        reasons.append("No unstructured text available")
                    if reasons:
                        logging.debug(f"ℹ️ Grobid fallback skipped: {'; '.join(reasons)}")

                # Partial match without year (relaxed attempt) - OUTSIDE Grobid block
                if processed_ref.year:
                    logging.debug("🔄 TRYING WITHOUT YEAR")

                    processed_ref_no_year = Reference(**{k: v for k, v in processed_ref.__dict__.items()})
                    processed_ref_no_year.year = ""

                    best_match3, best_score3 = await run_sparql_matching_loop(processed_ref_no_year, threshold, use_doi=use_doi)

                    if best_match3 and best_score3 >= threshold * cfg.no_year_threshold_factor:
                        best_match3['score'] = best_score3
                        logging.debug(f"Partial match without year (score={best_score3})")
                        return best_match3

                logging.debug("No match found after all attempts")
                all_scores = [s for s in [best_score, best_score2, best_score3] if s is not None and s > 0]
                highest_score = max(all_scores) if all_scores else None
                
                return {
                    'below_threshold': True,
                    'score': highest_score,
                    'score_original': best_score,
                    'score_grobid': best_score2 if best_score2 > 0 else None,
                    'score_no_year': best_score3 if best_score3 > 0 else None,
                    # NB: registra l'INVOCAZIONE, non l'esito. Prima qui stava
                    # `best_score2 > 0`, che diceva "No" anche quando GROBID era
                    # stato chiamato e non aveva restituito nulla: i due casi
                    # erano indistinguibili nei file di diagnostica.
                    'grobid_attempted': grobid_called,
                    'grobid_fields': grobid_fields,
                    'grobid_scored': best_score2 > 0,
                    'no_year_attempted': best_score3 > 0,
                    # diagnostics: how many queries could be formulated and sent,
                    # and the best candidate of each pass (None if none scored)
                    'queries_run': queries_run,
                    'queries_failed': queries_failed,
                    'best_candidates': {'original': best_match, 'grobid': best_match2,
                                        'no_year': best_match3},
                }

            except Exception as e:
                logging.error(f"Error processing reference: {e}")
                return None
            
    def _merge_reference_data(self, original_ref: Reference, grobid_ref: Reference, use_doi: bool = True):
        """Merge reference data from Grobid into original reference"""
        
        # Fields to merge ONLY if original is empty
        merge_if_empty = [
            ('year', 'year'),
            ('first_author_lastname', 'first_author_lastname'),
            ('volume', 'volume'),
        ]
        
        # Fields to PREFER from Grobid if available (more accurate)
        prefer_grobid = [
            ('article_title', 'article_title'),  # ← Grobid is very accurate
        ]

        # first_page is intentionally kept from the original (Crossref's page is
        # more reliable than Grobid's), i.e. simply not merged here, unless
        # grobid_page: then GROBID's page fills an empty one (Crossref's still wins).
        if self.matcher_config.grobid_page:
            merge_if_empty.append(('first_page', 'first_page'))

        merged_fields = []
        
        # Merge if empty
        for orig_field, grobid_field in merge_if_empty:
            orig_value = getattr(original_ref, orig_field, "")
            grobid_value = getattr(grobid_ref, grobid_field, "")
            
            if not orig_value and grobid_value:
                setattr(original_ref, orig_field, grobid_value)
                merged_fields.append(orig_field)
        
        # Prefer Grobid: overwrite the original whenever Grobid has a value
        # (Grobid's title segmentation is more reliable than Crossref's here).
        for orig_field, grobid_field in prefer_grobid:
            grobid_value = getattr(grobid_ref, grobid_field, "")
            if grobid_value:
                setattr(original_ref, orig_field, grobid_value)
                merged_fields.append(orig_field)
        
        if not original_ref.doi and grobid_ref.doi:
                original_ref.doi = grobid_ref.doi
                merged_fields.append('doi')
        
        if merged_fields:
            logging.debug(f"Merged fields: {', '.join(merged_fields)}")
            
    def _save_unmatched_references(self, unmatched_refs: List[Tuple[str, Reference, Optional[Dict]]], 
                                    output_file: str):
        """Save unmatched references with their metadata to CSV"""
        try:
            with open(output_file, 'w', newline='', encoding='utf-8') as f:
                writer = csv.DictWriter(f, fieldnames=[
                    'reference_id',
                    'year',
                    'volume',
                    'first_page',
                    'first_author_lastname',
                    'article_title',
                    'volume_title',
                    'journal_title',
                    'doi',
                    'unstructured',
                    'best_score',
                    'score_original',           
                    'score_after_grobid',       
                    'score_without_year',       
                    'grobid_attempted',
                    'grobid_fields',            # cosa ha restituito GROBID
                    'grobid_scored',            # il tentativo arricchito ha prodotto un punteggio
                    'threshold_failed',
                    'queries_failed',           # queries lost (timeout/errors): reprocess if > 0
                ])
                writer.writeheader()
                
                for ref_id, ref, score_info in unmatched_refs:
                    # Extract scores
                    if isinstance(score_info, dict):
                        best_score = score_info.get('score', 'N/A')
                        score_original = score_info.get('score_original', 'N/A')
                        score_grobid = score_info.get('score_grobid', 'N/A')
                        score_no_year = score_info.get('score_no_year', 'N/A')
                        grobid_attempted = 'Yes' if score_info.get('grobid_attempted') else 'No'
                        grobid_fields = score_info.get('grobid_fields', '') or ''
                        grobid_scored = 'Yes' if score_info.get('grobid_scored') else 'No'
                    elif isinstance(score_info, (int, float)):
                        best_score = score_info
                        score_original = score_info
                        score_grobid = 'N/A'
                        score_no_year = 'N/A'
                        grobid_attempted = 'No'
                        grobid_fields = ''
                        grobid_scored = 'No'
                    else:
                        best_score = 'N/A'
                        score_original = 'N/A'
                        score_grobid = 'N/A'
                        score_no_year = 'N/A'
                        grobid_attempted = 'No'
                        grobid_fields = ''
                        grobid_scored = 'No'
                    
                    writer.writerow({
                        'reference_id': ref_id,
                        'year': ref.year or '',
                        'volume': ref.volume or '',
                        'first_page': ref.first_page or '',
                        'first_author_lastname': ref.first_author_lastname or '',
                        'article_title': ref.article_title or '',
                        'volume_title': ref.volume_title or '',
                        'journal_title': ref.journal_title or '',
                        'doi': ref.doi or '',
                        'unstructured': ref.unstructured or '',
                        'best_score': best_score,
                        'score_original': score_original,
                        'score_after_grobid': score_grobid,
                        'score_without_year': score_no_year,
                        'grobid_attempted': grobid_attempted,
                        'grobid_fields': grobid_fields,
                        'grobid_scored': grobid_scored,
                        'threshold_failed': 'Yes' if best_score != 'N/A' else 'No',
                        'queries_failed': score_info.get('queries_failed', 0) if isinstance(score_info, dict) else 0,
                    })
            
            logging.info(f"Unmatched references saved to: {output_file}")
        except Exception as e:
            logging.error(f"Error saving unmatched references: {e}")
            
    async def process_file(self, input_file: str, output_file: str, threshold: int = 26, use_doi: bool = True, raw_content: bytes = None):
            """FIXED: Process file with proper error handling and use_doi parameter"""
            if raw_content is None and not os.path.exists(input_file):
                raise FileNotFoundError(f"Input file does not exist: {input_file}")
                
            _, extension = os.path.splitext(input_file)

            try:
                if extension.lower() == '.json':
                    await self._process_crossref_file(input_file, output_file, threshold, use_doi, raw_content=raw_content)
                elif extension.lower() == '.xml':
                    await self._process_tei_file(input_file, output_file, threshold, use_doi)
                else:
                    raise ValueError(f"Unsupported file format: {extension}")
            except Exception as e:
                logging.error(f"Error processing file {input_file}: {e}")
                raise

    async def _process_crossref_file(self, input_file: str, output_file: str, threshold: int, use_doi: bool = True, raw_content: bytes = None):        
        """Enhanced Crossref processing with comprehensive field tracking"""
        # Initialize comprehensive stats with ALL fields
        stats = new_stats_dict(include_grobid=True)

        stats_lock = asyncio.Lock()
        unmatched_lock = asyncio.Lock()
        reference_semaphore = asyncio.Semaphore(self.matcher_config.max_concurrent_references)
        async def process_single_reference(ref_data, index, matcher):
            """Process one reference concurrently"""
            async with reference_semaphore:
                try:
                    async with stats_lock:
                        stats['total_references'] += 1

                    logger.debug(f"📄 Processing Reference #{index}/{total_refs}")

                    # Extract fields using helper methods
                    author_lastname = self._extract_author(ref_data)
                    article_title = self._extract_title(ref_data)
                    year_val = self._extract_year_from_data(ref_data)
                    volume_val = ref_data.get('volume', '')
                    page_val = self._extract_page(ref_data)
                    doi_val = ref_data.get('DOI', '')
                    unstructured = ref_data.get('unstructured', '')
                    
                    ref = Reference(
                        year=str(year_val) if year_val else "",
                        first_author_lastname=author_lastname,
                        article_title=article_title,
                        volume=volume_val,
                        first_page=page_val,
                        doi=doi_val,
                        unstructured=unstructured
                    )
                    
                    # Track fields (thread-safe)
                    async with stats_lock:
                        if ref.first_author_lastname:
                            stats['refs_with_author'] += 1
                        if ref.get_main_title():
                            stats['refs_with_title'] += 1
                        if ref.doi:
                            stats['refs_with_doi'] += 1
                        if ref.year:
                            stats['refs_with_year'] += 1
                        if ref.volume:
                            stats['refs_with_volume'] += 1
                        if ref.first_page:
                            stats['refs_with_page'] += 1
                    
                    # Process (concurrent with other refs, sharing one matcher)
                    match = await self.process_reference(ref, matcher, threshold, use_doi, stats, stats_lock)
                    if match and not match.get('below_threshold', False):
                        logger.debug(f"🎉 MATCH FOUND! ref_{index} "
                                     f"query={match.get('query_type', 'unknown')} "
                                     f"score={match.get('score', 0)}")
                    else:
                        logger.debug(f"❌ NO MATCH FOUND for ref_{index}")
                    return {
                        'index': index,
                        'ref_id': f'ref_{index}',
                        'ref': ref,
                        'match': match,
                        'success': True
                    }
                    
                except Exception as e:
                    async with stats_lock:
                        stats['errors'] += 1
                    logging.error(f"Error processing {index}: {e}")
                    return {'index': index, 'success': False, 'error': str(e)}
        unmatched_refs = []
        
        # File reading with multiple encoding attempts
        data = None
        encodings = ['utf-8', 'utf-8-sig', 'cp1252', 'latin-1']
        
        logging.info(f"\n{'='*70}")
        logging.info(f"📂 PROCESSING CROSSREF FILE")
        logging.info(f"{'='*70}")
        logging.info(f"Input file: {os.path.basename(input_file)}")
        logging.info(f"Output file: {os.path.basename(output_file)}")
        logging.info(f"Threshold: {threshold}")
        logging.info(f"Use DOI: {use_doi}")
        logging.info(f"{'='*70}\n")
        
        for encoding in encodings:
            try:
                if raw_content is not None:
                    data = json.loads(raw_content.decode(encoding))
                else:
                    with open(input_file, 'r', encoding=encoding) as f:
                        data = json.load(f)
                logging.info(f"✅ Successfully read file with {encoding} encoding")
                break
            except (UnicodeDecodeError, json.JSONDecodeError) as e:
                if encoding == encodings[-1]:
                    logging.error(f"❌ Failed to read file with all encodings: {e}")
                    raise
                continue
        
        if not data:
            raise ValueError("Unable to load JSON data from file")

        # Validate JSON structure
        if 'message' not in data:
            logging.error(f"❌ Invalid JSON structure: missing 'message' key")
            logging.debug(f"Available keys: {list(data.keys())}")
            raise ValueError("Invalid Crossref JSON structure")

        # Check for 0 references
        ref_count = data['message'].get('reference-count', 0)

        if ref_count == 0 or 'reference' not in data['message']:
            logging.info(f"⚠️ File has 0 references (reference-count: {ref_count})")
            
            title = data['message'].get('title', ['Unknown'])
            if isinstance(title, list) and title:
                title = title[0]
            logging.info(f"📄 Paper: {str(title)[:80]}...")
            logging.info(f"🔗 DOI: {data['message'].get('DOI', 'Unknown')}")
            
            # Create empty output files
            os.makedirs(os.path.dirname(output_file) or '.', exist_ok=True)
            
            with open(output_file, 'w', newline='', encoding='utf-8') as csvfile:
                writer = csv.DictWriter(csvfile, fieldnames=[
                    'reference_id', 'article_title', 'matched_title',
                    'score', 'matched_doi', 'meta_id', 'query_type'
                ])
                writer.writeheader()
            
            stats_file = os.path.splitext(output_file)[0] + '_stats.txt'
            self._save_stats_file(stats, stats_file)
            
            unmatched_file = os.path.splitext(output_file)[0] + '_unmatched.csv'
            with open(unmatched_file, 'w', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                writer.writerow([
                    'reference_id', 'year', 'volume', 'first_page',
                    'first_author_lastname', 'article_title', 'volume_title',
                    'journal_title', 'doi', 'unstructured', 'best_score',
                    'threshold_failed'
                ])
            
            logging.info(f"✅ Created empty output files (0 references)")
            return
        
        total_refs = len(data['message']['reference'])
        logging.info(f"📊 Found {total_refs} references in file\n")

        os.makedirs(os.path.dirname(output_file) or '.', exist_ok=True)

        try:
            # Create concurrent tasks, sharing a single matcher (one rate limiter
            # + one connection pool) across every reference in the file. The
            # output CSV is written exactly once, after all results are in.
            logging.info(f"Creating {total_refs} concurrent tasks")
            results = []
            async with OpenCitationsMatcherThreadSafe(
                endpoint=self.matcher_endpoint, config=self.matcher_config,
                query_cache=self.query_cache, rate_limiter=self.rate_limiter,
            ) as matcher:
                # Started in surname order: QLever reuses the cached parts of the
                # previous query on the same surname (measured: about half the time
                # on the 2nd/3rd reference). Results are written in index order.
                refs = list(enumerate(data['message']['reference'], 1))
                refs.sort(key=lambda x: (self._extract_author(x[1]) or '').lower())
                tasks = [asyncio.ensure_future(process_single_reference(ref_data, i, matcher))
                         for i, ref_data in refs]

                logging.info("Starting concurrent processing")
                for coro in asyncio.as_completed(tasks):
                    result = await coro
                    results.append(result)
                    if len(results) % 10 == 0:
                        logging.info(f"Progress: {len(results)}/{total_refs}")

            # Sort by index and write the single output CSV
            results.sort(key=lambda x: x['index'])

            with open(output_file, 'w', newline='', encoding='utf-8') as csvfile:
                writer = csv.DictWriter(
                    csvfile,
                    fieldnames=['reference_id', 'article_title', 'matched_title',
                                'score', 'matched_doi', 'meta_id', 'query_type']
                )
                writer.writeheader()

                for result in results:
                    if not result['success']:
                        continue

                    match = result['match']

                    if match and not match.get('below_threshold', False):
                        async with stats_lock:
                            stats['matches_found'] += 1
                            query_type = match.get('query_type', 'unknown')
                            stats['query_types'][query_type] = stats['query_types'].get(query_type, 0) + 1
                            self._track_final_match_stats(match, result['ref'], stats)

                        writer.writerow({
                            'reference_id': result['ref_id'],
                            'article_title': result['ref'].get_main_title() or 'N/A',
                            'matched_title': match.get('title', {}).get('value', 'N/A'),
                            'score': match.get('score', 0),
                            'matched_doi': match.get('doi', {}).get('value', 'N/A'),
                            'meta_id': match.get('br', {}).get('value', 'N/A'),
                            'query_type': match.get('query_type', 'unknown')
                        })
                    else:
                        best_score = match.get('score') if match else None
                        failed = match.get('queries_failed', 0) if match else 0
                        if failed:   # same CSV values as the plain score, plus the lost queries
                            best_score = ({'score': best_score, 'score_original': best_score,
                                           'queries_failed': failed} if best_score is not None
                                          else {'queries_failed': failed})
                        async with unmatched_lock:
                            unmatched_refs.append((result['ref_id'], result['ref'], best_score))

            # Save unmatched references
            if unmatched_refs:
                unmatched_file = os.path.splitext(output_file)[0] + '_unmatched.csv'
                self._save_unmatched_references(unmatched_refs, unmatched_file)

            # Print and save stats
            logging.info(f"\n{'='*70}")
            logging.info(f"📊 FINAL STATISTICS")
            logging.info(f"{'='*70}")
            
            percentage = self._print_stats(stats, input_file)
            
            logging.info(f"\n📈 Detailed Breakdown:")
            logging.info(f"  References with author: {stats['refs_with_author']}/{stats['total_references']}")
            logging.info(f"  References with title: {stats['refs_with_title']}/{stats['total_references']}")
            logging.info(f"  References with DOI: {stats['refs_with_doi']}/{stats['total_references']}")
            logging.info(f"  References with year: {stats['refs_with_year']}/{stats['total_references']}")
            logging.info(f"  References with volume: {stats['refs_with_volume']}/{stats['total_references']}")
            logging.info(f"  References with page: {stats['refs_with_page']}/{stats['total_references']}")

            
            if stats['query_types']:
                logging.info(f"\n🔍 Query Type Distribution:")
                total_matches = sum(stats['query_types'].values())
                for qtype, count in sorted(stats['query_types'].items(), key=lambda x: x[1], reverse=True):
                    percentage_qtype = (count / total_matches * 100) if total_matches > 0 else 0
                    logging.info(f"  {qtype}: {count} ({percentage_qtype:.1f}%)")
            
            logging.info(f"{'='*70}\n")
            
            if stats['matches_found'] > 0:
                print(f"\n  ✓ {stats['matches_found']}/{stats['total_references']} matches " +
                    f"({percentage:.1f}%)" + 
                    (f" | {stats['errors']} errors" if stats['errors'] > 0 else ""))
            
            # Save stats file
            stats_file = os.path.splitext(output_file)[0] + '_stats.txt'
            self._save_stats_file(stats, stats_file)
            
        except Exception as e:
            logging.error(f"❌ Error writing output file {output_file}: {e}")
            import traceback
            logging.error(traceback.format_exc())
            raise

    async def _process_tei_file(self, input_file: str, output_file: str, threshold: int, use_doi: bool = True):
        """Enhanced TEI processing with comprehensive field tracking"""
        # Initialize comprehensive stats with ALL fields (same as Crossref)
        stats = new_stats_dict(include_grobid=True)
        stats_lock = asyncio.Lock()
        unmatched_lock = asyncio.Lock()
        unmatched_refs = []
        reference_semaphore = asyncio.Semaphore(self.matcher_config.max_concurrent_references)
        
        ns = {'tei': 'http://www.tei-c.org/ns/1.0'}

        logging.info(f"\n{'='*70}")
        logging.info(f"📂 PROCESSING TEI FILE")
        logging.info(f"{'='*70}")
        logging.info(f"Input file: {os.path.basename(input_file)}")
        logging.info(f"Output file: {os.path.basename(output_file)}")
        logging.info(f"Threshold: {threshold}")
        logging.info(f"{'='*70}\n")

        try:
            tree = ET.parse(input_file)
            root = tree.getroot()
        except ET.ParseError as e:
            logging.error(f"XML parsing error for {input_file}: {e}")
            raise
        except Exception as e:
            logging.error(f"Error reading TEI file {input_file}: {e}")
            raise

        os.makedirs(os.path.dirname(output_file) or '.', exist_ok=True)
        
        # Get bibl_structs and total_refs BEFORE defining the function
        bibl_structs = root.findall('.//tei:biblStruct', ns)
        total_refs = len(bibl_structs)
        logging.info(f"📊 Found {total_refs} biblStruct elements\n")
        
        async def process_single_bibl(bibl, index, matcher):
            """Process one TEI reference concurrently"""
            async with reference_semaphore:
                try:
                    async with stats_lock:
                        stats['total_references'] += 1

                    logger.debug(f"📄 Processing Reference #{index}/{total_refs}")

                    ref = self._parse_bibl_struct(bibl, ns)
                    if not ref:
                        logger.debug("⚠️ Could not parse biblStruct")
                        return {'index': index, 'success': False}
                    
                    # Track fields
                    async with stats_lock:
                        if ref.first_author_lastname:
                            stats['refs_with_author'] += 1
                        if ref.get_main_title():
                            stats['refs_with_title'] += 1
                        if ref.year:
                            stats['refs_with_year'] += 1
                        if ref.volume:
                            stats['refs_with_volume'] += 1
                        if ref.first_page:
                            stats['refs_with_page'] += 1
                        if ref.doi:
                            stats['refs_with_doi'] += 1
                    
                    # Process (sharing one matcher across the file)
                    match = await self.process_reference(ref, matcher, threshold, use_doi, stats, stats_lock)

                    ref_id = bibl.get('{http://www.w3.org/XML/1998/namespace}id', f'ref_{index}')

                    if match and not match.get('below_threshold', False):
                        logger.debug(f"🎉 MATCH FOUND! {ref_id} "
                                     f"query={match.get('query_type', 'unknown')} "
                                     f"score={match.get('score', 0)}")
                    else:
                        logger.debug(f"❌ NO MATCH FOUND for {ref_id}")

                    return {
                        'index': index,
                        'ref_id': ref_id,
                        'ref': ref,
                        'match': match,
                        'success': True
                    }
                    
                except Exception as e:
                    async with stats_lock:
                        stats['errors'] += 1
                    logging.error(f"Error processing {index}: {e}")
                    import traceback
                    logging.debug(traceback.format_exc())
                    return {'index': index, 'success': False}

        try:
            # Create concurrent tasks
            # Share a single matcher (one rate limiter + connection pool) across
            # every reference in the file.
            results = []
            async with OpenCitationsMatcherThreadSafe(
                endpoint=self.matcher_endpoint, config=self.matcher_config,
                query_cache=self.query_cache, rate_limiter=self.rate_limiter,
            ) as matcher:
                tasks = [
                    process_single_bibl(bibl, i, matcher)
                    for i, bibl in enumerate(bibl_structs, 1)
                ]

                logging.info(f"🚀 Starting concurrent processing of {len(tasks)} references")
                for coro in asyncio.as_completed(tasks):
                    result = await coro
                    results.append(result)
                    if len(results) % 10 == 0:
                        logging.info(f"Progress: {len(results)}/{total_refs}")

            # Sort by index
            results.sort(key=lambda x: x['index'])
            
            # WRITE RESULTS TO CSV
            with open(output_file, 'w', newline='', encoding='utf-8') as csvfile:
                writer = csv.DictWriter(
                    csvfile,
                    fieldnames=[
                        'reference_id',
                        'article_title',
                        'matched_title',
                        'score',
                        'matched_doi',
                        'meta_id',
                        'query_type'
                    ]
                )
                writer.writeheader()
                
                for result in results:
                    if not result['success']:
                        continue
                    
                    match = result['match']
                    
                    if match and not match.get('below_threshold', False):
                        # Update stats
                        async with stats_lock:
                            stats['matches_found'] += 1
                            query_type = match.get('query_type', 'unknown')
                            stats['query_types'][query_type] = stats['query_types'].get(query_type, 0) + 1
                            self._track_final_match_stats(match, result['ref'], stats)
                        
                        # Write row
                        writer.writerow({
                            'reference_id': result['ref_id'],
                            'article_title': result['ref'].get_main_title() or 'N/A',
                            'matched_title': match.get('title', {}).get('value', 'N/A'),
                            'score': match.get('score', 0),
                            'matched_doi': match.get('doi', {}).get('value', 'N/A'),
                            'meta_id': match.get('br', {}).get('value', 'N/A'),
                            'query_type': match.get('query_type', 'unknown')
                        })
                    else:
                        score_info = match if isinstance(match, dict) else None

                        async with unmatched_lock:
                            unmatched_refs.append((result['ref_id'], result['ref'], score_info))
            
            # Save unmatched references
            if unmatched_refs:
                unmatched_file = os.path.splitext(output_file)[0] + '_unmatched.csv'
                self._save_unmatched_references(unmatched_refs, unmatched_file)
            
            # Print and save stats
            logging.info(f"\n{'='*70}")
            logging.info(f"📊 FINAL STATISTICS")
            logging.info(f"{'='*70}")
            
            percentage = self._print_stats(stats, input_file)
            
            logging.info(f"\n📈 Detailed Breakdown:")
            logging.info(f"  References with author: {stats['refs_with_author']}/{stats['total_references']}")
            logging.info(f"  References with title: {stats['refs_with_title']}/{stats['total_references']}")
            logging.info(f"  References with DOI: {stats['refs_with_doi']}/{stats['total_references']}")
            
            if stats['query_types']:
                logging.info(f"\n🔍 Query Type Distribution:")
                total_matches = sum(stats['query_types'].values())
                for qtype, count in sorted(stats['query_types'].items(), key=lambda x: x[1], reverse=True):
                    percentage_qtype = (count / total_matches * 100) if total_matches > 0 else 0
                    logging.info(f"  {qtype}: {count} ({percentage_qtype:.1f}%)")
            
            logging.info(f"{'='*70}\n")
            
            if stats['matches_found'] > 0:
                print(f"\n  ✓ {stats['matches_found']}/{stats['total_references']} matches " +
                    f"({percentage:.1f}%)" + 
                    (f" | {stats['errors']} errors" if stats['errors'] > 0 else ""))
            
            # Save stats file
            stats_file = os.path.splitext(output_file)[0] + '_stats.txt'
            self._save_stats_file(stats, stats_file)
            
        except Exception as e:
            logging.error(f"❌ Error writing output file {output_file}: {e}")
            import traceback
            logging.error(traceback.format_exc())
            raise
        
    @staticmethod
    def _parse_bibl_struct(bibl: ET.Element, ns: Dict) -> Optional[Reference]:
            """FIXED: More robust biblStruct parsing with error handling"""
            try:
                ref = Reference()

                # Extract year
                date = bibl.find('.//tei:date[@when]', ns)
                if date is not None:
                    when_attr = date.get('when', '')
                    if when_attr and len(when_attr) >= 4:
                        ref.year = when_attr[:4]

                # Extract first author surname
                authors = bibl.findall('.//tei:author/tei:persName/tei:surname', ns)
                if authors and authors[0].text:
                    ref.first_author_lastname = authors[0].text.strip()

                # Extract titles with priority: analytic > monograph
                analytic = bibl.find('tei:analytic', ns)
                if analytic is not None:
                    title_elem = analytic.find('tei:title', ns)
                    if title_elem is not None and title_elem.text:
                        ref.article_title = title_elem.text.strip()

                # If no analytic title, check monograph titles
                if not ref.article_title:
                    monogr = bibl.find('tei:monogr', ns)
                    if monogr is not None:
                        # Try book title first
                        m_title = monogr.find('tei:title[@level="m"]', ns)
                        if m_title is not None and m_title.text:
                            ref.volume_title = m_title.text.strip()
                        
                        # Then journal title
                        j_title = monogr.find('tei:title[@level="j"]', ns)
                        if j_title is not None and j_title.text:
                            ref.journal_title = j_title.text.strip()

                # Extract volume
                volume_elem = bibl.find('.//tei:biblScope[@unit="volume"]', ns)
                if volume_elem is not None and volume_elem.text:
                    ref.volume = volume_elem.text.strip()

                # Extract first page
                page_elem = bibl.find('.//tei:biblScope[@unit="page"]', ns)
                if page_elem is not None:
                    if page_elem.get('from'):
                        ref.first_page = page_elem.get('from').strip()
                    elif page_elem.text:
                        # Handle page ranges like "123-130"
                        page_text = page_elem.text.strip()
                        if '-' in page_text:
                            ref.first_page = page_text.split('-')[0].strip()
                        else:
                            ref.first_page = page_text

                ref.doi = tei_doi(bibl, ns)
                # the original citation string, present when GROBID ran with
                # includeRawCitations=1: used by the GROBID pass like Crossref 'unstructured'
                raw = bibl.find('.//tei:note[@type="raw_reference"]', ns)
                if raw is not None:
                    ref.unstructured = ' '.join(''.join(raw.itertext()).split())

                return ref

            except Exception as e:
                logging.info(f"Error parsing biblStruct: {e}")
                return None

    @staticmethod
    def _print_stats(stats: Dict, source_file: str = "") -> float:
        """Enhanced stats printing with error reporting - returns percentage"""
        total = stats.get('total_references', 0)
        matches = stats.get('matches_found', 0)
        errors = stats.get('errors', 0)
        percentage = (matches / total * 100) if total > 0 else 0.0

        logging.info(f"=== Processing Statistics for {os.path.basename(source_file) if source_file else 'file'} ===")
        logging.info(f"Total references processed: {total}")
        logging.info(f"Total matches found: {matches}")
        logging.info(f"Processing errors: {errors}")
        logging.info(f"Match percentage: {percentage:.2f}%")
        logging.info("=" * 50)
        
        return percentage

    @staticmethod
    def _save_stats_file(stats: Dict, output_file: str):
        """
        Save comprehensive statistics including all field coverage and match data.

        Also writes a machine-readable JSON sidecar (``*_stats.json``) so the
        aggregation step can re-read exact values instead of regex-scraping the
        human-readable text.
        """
        # Machine-readable sidecar first (cheap, and useful even if the pretty
        # text write below fails for some reason).
        try:
            json_file = os.path.splitext(output_file)[0] + '.json'
            with open(json_file, 'w', encoding='utf-8') as jf:
                json.dump(stats, jf, ensure_ascii=False, indent=2)
        except Exception as e:
            logging.debug(f"Could not write stats JSON sidecar: {e}")

        try:
            total = stats.get('total_references', 0)
            matches = stats.get('matches_found', 0)
            errors = stats.get('errors', 0)
            percentage = (matches / total * 100) if total > 0 else 0.0
            
            # Get all coverage stats
            refs_with_doi = stats.get('refs_with_doi', 0)
            refs_with_title = stats.get('refs_with_title', 0)
            refs_with_author = stats.get('refs_with_author', 0)
            refs_with_year = stats.get('refs_with_year', 0)
            refs_with_volume = stats.get('refs_with_volume', 0)
            refs_with_page = stats.get('refs_with_page', 0)
            
            # Get all match stats
            doi_matches = stats.get('doi_matches', 0) 
            author_exact_matches = stats.get('author_exact_matches', 0)
            year_exact_matches = stats.get('year_exact_matches', 0)
            year_adjacent_matches = stats.get('year_adjacent_matches', 0)
            title_exact_matches = stats.get('title_exact_matches', 0)
            title_fuzzy_matches = stats.get('title_fuzzy_matches', 0)
            volume_matches = stats.get('volume_matches', 0)
            page_matches = stats.get('page_matches', 0)

            query_types = stats.get('query_types', {})

            with open(output_file, 'w', encoding='utf-8') as f:
                f.write(f"Processing Statistics\n")
                f.write(f"{'='*50}\n")
                f.write(f"Total references processed: {total}\n")
                f.write(f"Total matches found: {matches}\n")
                f.write(f"Processing errors: {errors}\n")
                f.write(f"Match percentage: {percentage:.2f}%\n")
                
                # Write coverage breakdown
                f.write(f"\nCoverage Breakdown:\n")
                f.write(f"{'─'*50}\n")
                f.write(f"References with DOI: {refs_with_doi}\n")
                f.write(f"References with title: {refs_with_title}\n")
                f.write(f"References with author: {refs_with_author}\n")
                f.write(f"References with year: {refs_with_year}\n")
                f.write(f"References with volume: {refs_with_volume}\n")
                f.write(f"References with page: {refs_with_page}\n")

                # Write field match statistics
                f.write(f"\nField Match Statistics:\n")
                f.write(f"{'─'*50}\n")
                
                # DOI matches - CORRECTED
                f.write(f"DOI matches: {doi_matches}")  
                if refs_with_doi > 0:
                    doi_pct = (doi_matches / refs_with_doi * 100)
                    f.write(f" ({doi_pct:.1f}% of refs with DOI)\n")
                else:
                    f.write("\n")
                
                # Author matches
                if refs_with_author > 0:
                    author_percentage = (author_exact_matches / refs_with_author * 100)
                    f.write(f"Author exact matches: {author_exact_matches} ({author_percentage:.1f}%)\n")
                else:
                    f.write(f"Author exact matches: {author_exact_matches}\n")
                
                # Year matches
                if refs_with_year > 0:
                    year_percentage = ((year_exact_matches + year_adjacent_matches) / refs_with_year * 100)
                    f.write(f"Year exact matches: {year_exact_matches}\n")
                    f.write(f"Year adjacent matches (±1): {year_adjacent_matches}\n")
                    f.write(f"Year total match rate: {year_percentage:.1f}%\n")
                else:
                    f.write(f"Year exact matches: {year_exact_matches}\n")
                    f.write(f"Year adjacent matches (±1): {year_adjacent_matches}\n")
                
                # Title matches
                if refs_with_title > 0:
                    title_total = title_exact_matches + title_fuzzy_matches
                    title_percentage = (title_total / refs_with_title * 100)
                    f.write(f"Title exact matches: {title_exact_matches}\n")
                    f.write(f"Title fuzzy matches: {title_fuzzy_matches}\n")
                    f.write(f"Title total match rate: {title_percentage:.1f}%\n")
                else:
                    f.write(f"Title exact matches: {title_exact_matches}\n")
                    f.write(f"Title fuzzy matches: {title_fuzzy_matches}\n")
                
                # Volume matches
                if refs_with_volume > 0:
                    volume_percentage = (volume_matches / refs_with_volume * 100)
                    f.write(f"Volume matches: {volume_matches} ({volume_percentage:.1f}%)\n")
                else:
                    f.write(f"Volume matches: {volume_matches}\n")
                
                # Page matches
                if refs_with_page > 0:
                    page_percentage = (page_matches / refs_with_page * 100)
                    f.write(f"Page matches: {page_matches} ({page_percentage:.1f}%)\n")
                else:
                    f.write(f"Page matches: {page_matches}\n")
                
                # Write query type distribution
                if query_types:
                    f.write(f"\nQuery Type Distribution:\n")
                    f.write(f"{'─'*50}\n")
                    total_query = sum(query_types.values())
                    for qtype, count in sorted(query_types.items(), key=lambda x: x[1], reverse=True):
                        qtype_percentage = (count / total_query * 100) if total_query > 0 else 0
                        f.write(f"  {qtype}: {count} ({qtype_percentage:.1f}%)\n")

                # Write Grobid statistics
                grobid_fallbacks = stats.get('grobid_fallbacks', 0)
                grobid_successes = stats.get('grobid_successes', 0)
                if grobid_fallbacks > 0 or grobid_successes > 0:
                    f.write(f"\nGrobid Fallback Statistics:\n")
                    f.write(f"{'─'*50}\n")
                    f.write(f"Grobid fallback attempts: {grobid_fallbacks}\n")
                    f.write(f"Successful matches after Grobid: {grobid_successes}\n")
                    if grobid_fallbacks > 0:
                        grobid_success_rate = (grobid_successes / grobid_fallbacks * 100)
                        f.write(f"Grobid success rate: {grobid_success_rate:.1f}%\n")

                f.write(f"\nTimestamp: {datetime.now().isoformat()}\n")
            
            logging.info(f"Statistics saved to: {output_file}")
            
        except Exception as e:
            logging.error(f"Error writing stats file {output_file}: {e}")
            
    def _track_final_match_stats(self, match: Dict, ref: Reference, stats: Dict):
        """
        Track field contributions for the FINAL accepted match only.
        Called ONCE per successful match, not for every candidate.
        """
        if not match or not stats:
            return
        
        try:
            # DOI contribution
            if ref.doi:
                if 'doi' not in match:
                    logging.debug(f"⚠️ Reference has DOI but match result doesn't have 'doi' field")
                    logging.debug(f"   Ref DOI: {ref.doi}")
                    logging.debug(f"   Match keys: {list(match.keys())}")
                elif match['doi'] is None or (isinstance(match['doi'], dict) and not match['doi'].get('value')):
                    logging.debug(f"⚠️ Match has 'doi' field but it's None or empty")
                else:
                    ref_doi = ref.doi.lower().strip()

                    # Gestisci sia dict che string
                    if isinstance(match['doi'], dict):
                        result_doi = match['doi']['value'].lower().strip()
                    else:
                        result_doi = str(match['doi']).lower().strip()

                    if ref_doi == result_doi:
                        stats['doi_matches'] = stats.get('doi_matches', 0) + 1
                        logging.debug(f"✅ DOI MATCH: {ref_doi}")
                    else:
                        logging.debug(f"❌ DOI MISMATCH: ref={ref_doi} vs result={result_doi}")
            
            # Author contribution
            if ref.first_author_lastname and 'author_name' in match:
                try:
                    if author_names_match(ref.first_author_lastname, match['author_name']['value']):
                        stats['author_exact_matches'] = stats.get('author_exact_matches', 0) + 1
                except Exception as e:
                    logging.debug(f"Error checking author match: {e}")
            
            # Year contribution
            if ref.year and 'pub_date' in match:
                try:
                    ref_year = self._extract_year(ref.year)
                    result_year = int(match['pub_date']['value'][:4])
                    
                    if ref_year == result_year:
                        stats['year_exact_matches'] = stats.get('year_exact_matches', 0) + 1
                    elif ref_year and abs(ref_year - result_year) == 1:
                        stats['year_adjacent_matches'] = stats.get('year_adjacent_matches', 0) + 1
                except (ValueError, KeyError, IndexError):
                    pass
            
            # Title contribution
            if 'title' in match and ref.get_main_title():
                try:
                    result_title = self._normalize_title(match['title']['value'])
                    titles_to_check = [ref.article_title, ref.volume_title, ref.journal_title]
                    
                    best_score = 0
                    for title in titles_to_check:
                        if title:
                            record_title = self._normalize_title(title)
                            
                            if record_title == result_title:
                                similarity = 100
                            else:
                                ratio = fuzz.ratio(record_title, result_title)
                                partial = fuzz.partial_ratio(record_title, result_title)
                                token_sort = fuzz.token_sort_ratio(record_title, result_title)
                                token_set = fuzz.token_set_ratio(record_title, result_title)
                                similarity = max(ratio, partial, token_sort, token_set)
                            
                            best_score = max(best_score, similarity)
                    
                    if best_score == 100:
                        stats['title_exact_matches'] = stats.get('title_exact_matches', 0) + 1
                    elif best_score >= 75:
                        stats['title_fuzzy_matches'] = stats.get('title_fuzzy_matches', 0) + 1
                except Exception as e:
                    logging.debug(f"Error checking title match: {e}")
            
            # Volume contribution
            if ref.volume and 'volume_num' in match:
                if ref.volume == match['volume_num']['value']:
                    stats['volume_matches'] = stats.get('volume_matches', 0) + 1
            
            # Page contribution
            if ref.first_page and 'start_page' in match:
                ref_page = ref.first_page.lstrip('0')
                result_page = match['start_page']['value'].lstrip('0')
                
                if ref_page == result_page:
                    stats['page_matches'] = stats.get('page_matches', 0) + 1
        
        except Exception as e:
            logging.info(f"Error tracking final match stats: {e}")
            
    def quick_validate_output(self, csv_file: str, stats_file: str) -> Tuple[bool, str]:
        """
        Quick validation - checks if files exist and aren't empty.
        Returns (is_valid, error_message)
        """
        # Check CSV exists and has data
        if not os.path.exists(csv_file):
            return False, "CSV missing"
        
        if os.path.getsize(csv_file) < 100:
            return False, "CSV empty"
        
        # Check stats exists and isn't tiny
        if not os.path.exists(stats_file):
            return False, "Stats missing"
        
        if os.path.getsize(stats_file) < 500:
            return False, "Stats too small"
        
        return True, "OK"

    async def process_file_with_retry(self, input_file: str, output_file: str,
                                      threshold: int = 26, use_doi: bool = True,
                                      max_retries: int = 2, raw_content: bytes = None) -> bool:
        """
        Process with automatic retry if validation fails.
        Returns True if successful, False otherwise.
        """
        stats_file = os.path.splitext(output_file)[0] + '_stats.txt'
        
        for attempt in range(1, max_retries + 1):
            try:
                # Process the file using original method
                await self.process_file(input_file, output_file, threshold, use_doi, raw_content=raw_content)

                # Output validation is opt-in (--validate-output): without it a
                # successful run is accepted as is; exceptions are still retried below.
                if not self.validate_output:
                    return True

                # Quick validation
                is_valid, reason = self.quick_validate_output(output_file, stats_file)
                
                if is_valid:
                    if attempt > 1:
                        logging.info(f"✅ {os.path.basename(input_file)}: Success on attempt {attempt}")
                    return True
                
                # If validation failed and we have retries left
                if attempt < max_retries:
                    logging.warning(f"⚠️ {os.path.basename(input_file)}: {reason}, retrying (attempt {attempt+1}/{max_retries})...")
                    # Clean up failed outputs
                    if os.path.exists(output_file):
                        os.remove(output_file)
                    if os.path.exists(stats_file):
                        os.remove(stats_file)
                    # Brief pause before retry
                    await asyncio.sleep(1)  
                else:
                    logging.error(f"❌ {os.path.basename(input_file)}: {reason} after {max_retries} attempts")
                    return False
                    
            except Exception as e:
                logging.error(f"❌ {os.path.basename(input_file)} attempt {attempt}: {e}")
                # Clean up on exception
                if os.path.exists(output_file):
                    try:
                        os.remove(output_file)
                    except OSError:
                        pass
                if os.path.exists(stats_file):
                    try:
                        os.remove(stats_file)
                    except OSError:
                        pass
                
                if attempt < max_retries:
                    logging.info(f"Retrying after exception...")
                    await asyncio.sleep(1)
                else:
                    logging.error(f"❌ All {max_retries} attempts failed")
                    return False
        
        return False
class BatchProcessor:
    """Memory-efficient batch processor with incremental checkpointing"""
    
    def __init__(self, reference_processor: 'ReferenceProcessor',
             batch_size: int = 3, pause_duration: int = 0, error_threshold: int = 10,
             use_doi: bool = True, checkpoint_interval: int = 10):
        self.reference_processor = reference_processor
        self.batch_size = batch_size
        self.pause_duration = pause_duration
        self.error_threshold = error_threshold
        self.use_doi = use_doi
        self.checkpoint_interval = checkpoint_interval
        self._checkpoint_lock = threading.Lock()
        # Logging is configured once in main() via setup_logging(); this class
        # must not call logging.basicConfig (it was a silent no-op here because
        # the root logger already had handlers, and only added confusion).

    @staticmethod
    def _default_checkpoint_path(output_dir: str, checkpoint_file: Optional[str]) -> str:
        """Resolve the checkpoint path.

        By default the checkpoint lives *inside* the output directory, so batch
        runs with different ``-o`` folders (or different configs) track their
        progress independently instead of clobbering one shared file in the CWD.
        An explicit ``checkpoint_file`` still overrides this.
        """
        if checkpoint_file:
            return checkpoint_file
        return os.path.join(output_dir, 'processing_checkpoint.pkl')

    async def process_directory(self, input_dir: str, output_dir: str, threshold: int = 26,
                           checkpoint_file: Optional[str] = None,
                           force_restart: bool = False) -> Optional[str]:
        """Memory-efficient directory processing with progress tracking and aggregate stats"""
        if not os.path.exists(input_dir):
            raise FileNotFoundError(f"Input directory not found: {input_dir}")
        
        is_tar = input_dir.endswith('.tar.gz')
        tar = tarfile.open(input_dir, 'r:gz') if is_tar else None
        
        os.makedirs(output_dir, exist_ok=True)
        checkpoint_file = self._default_checkpoint_path(output_dir, checkpoint_file)

        if force_restart:
            logging.info("Force restart requested - resetting checkpoint")
            self.reset_checkpoint(checkpoint_file)

        with self._checkpoint_lock:
            processed_files = self.load_checkpoint(checkpoint_file)

        all_names = tar.getnames() if is_tar else os.listdir(input_dir)
        # name order (listdir's is arbitrary): input split in surname order stays in that order
        input_files = sorted(
            f for f in all_names
            if f.endswith(('.xml', '.json')) and f not in processed_files
        )
        
        total_files = len(input_files)
        
        if not input_files:
            print("✓ No new files to process.")
            if tar is not None:
                tar.close()
            return

        print(f"\n📁 Processing {total_files} files from: {input_dir}")
        print(f"💾 Already processed: {len(processed_files)} files\n")

        # Aggregate stats
        aggregate_stats = new_stats_dict(include_grobid=True, include_files=True)

        error_500_count = 0
        files_since_checkpoint = 0
        current_batch_processed = set()

        # Progress bar for overall file processing
        with tqdm(total=total_files, desc="Overall Progress", unit="file", 
                position=0, leave=True, ncols=100) as pbar:
            
            for i in range(0, total_files, self.batch_size):
                batch_files = input_files[i:i + self.batch_size]
                batch_num = i // self.batch_size + 1
                total_batches = (total_files - 1) // self.batch_size + 1
                
                pbar.set_description(f"Batch {batch_num}/{total_batches}")

                tasks = []
                file_info = []
                
                for filename in batch_files:
                    input_path = filename if is_tar else os.path.join(input_dir, filename)
                    output_path = os.path.join(output_dir, f"{os.path.splitext(filename)[0]}_matches.csv")
                    
                    raw = tar.extractfile(filename).read() if is_tar else None
                    
                    # Create async task
                    task = self.reference_processor.process_file_with_retry(input_path, output_path, threshold, self.use_doi, max_retries=2, raw_content=raw)
                    tasks.append(task)
                    file_info.append((filename, output_path))
                
                # Run all tasks concurrently
                results = await asyncio.gather(*tasks, return_exceptions=True)
                
                # Process results
                for result, (filename, output_path) in zip(results, file_info):
                    try:
                        # Check if result is an exception
                        if isinstance(result, Exception):
                            logging.error(f"Error processing {filename}: {result}")
                            error_500_count += 1
                            aggregate_stats['files_with_errors'] += 1
                            pbar.update(1)
                            continue

                        # Per-file stats are NOT merged here: the authoritative
                        # aggregate is rebuilt from disk by _aggregate_all_stats()
                        # below, so merging in-loop was redundant work that also
                        # race-conditioned with late writes.

                        # Update progress
                        pbar.set_postfix_str(f"✓ {filename[:30]}...")
                        current_batch_processed.add(filename)
                        files_since_checkpoint += 1
                        pbar.update(1)
                        
                        if files_since_checkpoint >= self.checkpoint_interval:
                            processed_files.update(current_batch_processed)
                            self.save_checkpoint(checkpoint_file, processed_files)
                            current_batch_processed.clear()
                            files_since_checkpoint = 0
                    
                    except Exception as e:
                        logging.error(f"Error handling result for {filename}: {e}")
                        aggregate_stats['files_with_errors'] += 1
                        pbar.update(1)
                if current_batch_processed:
                    with self._checkpoint_lock:
                        processed_files.update(current_batch_processed)
                        self.save_checkpoint(checkpoint_file, processed_files)
                    current_batch_processed.clear()
                
                if batch_num % 10 == 0:
                    self.compress_checkpoint(checkpoint_file)
                
                if error_500_count >= self.error_threshold:
                    pbar.write(f"\n⚠ Too many errors ({error_500_count}). Pausing 5 minutes...")
                    await asyncio.sleep(300)  # async sleep: don't block the event loop
                    error_500_count = 0

                if i + self.batch_size < total_files:
                    await asyncio.sleep(self.pause_duration)

            with self._checkpoint_lock:
                if current_batch_processed:
                    processed_files.update(current_batch_processed)
                self.save_checkpoint(checkpoint_file, processed_files)
        
        # Generate aggregate report
        print(f"\n✓ Complete! Processed {len(processed_files)} total files")
        print(f"\n📊 Generating aggregate report...")

        try:
            # Wait a moment for any in-flight writes to complete
            await asyncio.sleep(2)

            # Re-aggregate ALL stats files from disk: this is the single
            # authoritative aggregation (avoids the previous race with late writes).
            logging.info("Performing final aggregation of all stats files...")
            aggregate_stats = self._aggregate_all_stats(output_dir)

            self._print_aggregate_stats(aggregate_stats, output_dir)
            self._save_aggregate_stats_file(aggregate_stats, output_dir)

            # VALIDATION: Check all outputs for failures (AFTER re-aggregation)
            logging.info("\n" + "="*80)
            logging.info("🔍 Validating all outputs...")
            logging.info("="*80)
            
            validation_results = self.validate_all_outputs(output_dir)
            
            if validation_results['failed_files']:
                failed_count = len(validation_results['failed_files'])
                logging.warning(f"\n⚠️  {failed_count} files failed validation:")
                for fname, reason in validation_results['failed_files']:
                    logging.warning(f"  • {fname}: {reason}")
                
                # Save failed files list
                failed_list_path = os.path.join(output_dir, 'FAILED_FILES.txt')
                with open(failed_list_path, 'w', encoding='utf-8') as f:
                    f.write(f"Files that failed validation: {failed_count}\n")
                    f.write("="*80 + "\n\n")
                    for fname, reason in validation_results['failed_files']:
                        f.write(f"{fname}: {reason}\n")
                
                logging.warning(f"Failed files list saved to: {failed_list_path}")
                logging.warning("\nTo fix: Run validate_and_cleanup.py")
            else:
                logging.info("✅ All files validated successfully!")
            
            # Generate report with complete data (LAST)
            generate_processing_report(output_dir, aggregate_stats)
            logging.info(f"✅ HTML report generated: {os.path.join(output_dir, 'processing_report.html')}")
            
            logging.info(f"\n{'='*50}")
            logging.info("Processing complete!")
            
        except Exception as e:
            logging.error(f"Error generating aggregate report: {e}")

        if tar is not None:
            tar.close()

    async def process_dump(self, dump_path: str, output_dir: str, threshold: int = 26,
                           checkpoint_file: Optional[str] = None,
                           force_restart: bool = False, limit: int = 0):
        """Stream a Crossref DUMP work-by-work (scale-safe; no full expansion).

        A dump ({"items":[...]} per file, as a .json or a .tar.gz of such files)
        can be terabytes uncompressed — far too big to expand to temp files up
        front. This reads ONE tar member at a time, turns each work into an
        in-memory ``{"message": work}`` payload, and matches it through the normal
        pipeline via ``raw_content`` (no temp files). Peak disk/RAM stays bounded
        regardless of dump size. Resumable via the per-output-dir checkpoint;
        ``limit`` caps how many new works are processed this run.
        """
        os.makedirs(output_dir, exist_ok=True)
        checkpoint_file = self._default_checkpoint_path(output_dir, checkpoint_file)
        if force_restart:
            logging.info("Force restart requested - resetting checkpoint")
            self.reset_checkpoint(checkpoint_file)
        with self._checkpoint_lock:
            processed_files = self.load_checkpoint(checkpoint_file)

        is_tar = dump_path.endswith('.tar.gz')
        tar = tarfile.open(dump_path, 'r:gz') if is_tar else None

        print(f"\n📦 Streaming Crossref dump: {dump_path}")
        print(f"💾 Already processed: {len(processed_files)} works"
              + (f" | limit this run: {limit}" if limit else "") + "\n")

        error_500_count = 0
        submitted = 0
        current_batch_processed: Set[str] = set()
        files_since_checkpoint = 0

        # Works with no references have nothing to match: the matcher would only
        # write three empty per-work files for each (about half of a Crossref dump).
        # They are recorded here instead, one line each (work, DOI, reference-count),
        # and marked done in the checkpoint exactly like a processed work.
        noref_path = os.path.join(output_dir, 'works_without_references.tsv')
        noref_new = not os.path.exists(noref_path)
        noref_out = open(noref_path, 'a', encoding='utf-8')
        if noref_new:
            noref_out.write("work\tdoi\treference_count\n")
        n_noref = 0

        def _checkpoint_if_due():
            nonlocal files_since_checkpoint
            if files_since_checkpoint >= self.checkpoint_interval:
                noref_out.flush()  # never checkpoint a work before its line is written
                with self._checkpoint_lock:
                    processed_files.update(current_batch_processed)
                    self.save_checkpoint(checkpoint_file, processed_files)
                current_batch_processed.clear()
                files_since_checkpoint = 0

        def _iter_members():
            """Yield (base_name, parsed_json) streaming the input IN ORDER.

            Uses ``for m in tar`` (sequential read) — NOT ``tar.getnames()`` /
            ``tar.extractfile(name)``, which would decompress the whole (possibly
            multi-terabyte) archive up front and then re-seek per member
            (quadratic on a gzip stream). Streaming keeps it O(archive size).
            """
            if is_tar:
                for m in tar:
                    if not (m.isfile() and m.name.endswith('.json')):
                        continue
                    fh = tar.extractfile(m)
                    if fh is None:
                        continue
                    base = os.path.splitext(os.path.basename(m.name))[0]
                    try:
                        yield base, json.load(fh)
                    finally:
                        fh.close()
            else:
                with open(dump_path, 'r', encoding='utf-8') as f:
                    yield os.path.splitext(os.path.basename(dump_path))[0], json.load(f)

        async def _flush(batch):
            nonlocal error_500_count, files_since_checkpoint
            # Pass a ".json" input name so process_file routes to the Crossref
            # parser by extension (the content itself comes from raw_content).
            tasks = [
                self.reference_processor.process_file_with_retry(
                    f"{wn}.json", op, threshold, self.use_doi, max_retries=2, raw_content=raw)
                for (wn, op, raw) in batch
            ]
            results = await asyncio.gather(*tasks, return_exceptions=True)
            for (wn, op, raw), res in zip(batch, results):
                if isinstance(res, Exception):
                    logging.error(f"Error processing {wn}: {res}")
                    error_500_count += 1
                    continue
                current_batch_processed.add(f"{wn}.json")
                files_since_checkpoint += 1
            _checkpoint_if_due()
            if error_500_count >= self.error_threshold:
                logging.warning(f"⚠ Too many errors ({error_500_count}). Pausing 5 minutes...")
                await asyncio.sleep(300)
                error_500_count = 0
            elif self.pause_duration:
                await asyncio.sleep(self.pause_duration)

        try:
            batch = []
            stop = False
            for base, data in _iter_members():
                if stop:
                    break
                if not data:
                    continue
                items = data.get('items', []) if isinstance(data, dict) else (data or [])
                for i, work in enumerate(items):
                    work_name = f"{base}_w{i}"
                    if f"{work_name}.json" in processed_files:
                        continue  # already done (resume) — no expansion, no re-query
                    # Same rule the matcher applies (_process_crossref_file): with no
                    # reference-count or no reference list there is nothing to match.
                    if not work.get('reference-count', 0) or not work.get('reference'):
                        noref_out.write(f"{work_name}\t{work.get('DOI', '')}\t"
                                        f"{work.get('reference-count', 0)}\n")
                        n_noref += 1
                        current_batch_processed.add(f"{work_name}.json")
                        files_since_checkpoint += 1
                        _checkpoint_if_due()
                        submitted += 1  # still counts towards --limit, as before
                        if limit and submitted >= limit:
                            stop = True
                            break
                        continue
                    raw = json.dumps({'message': work}, ensure_ascii=False).encode('utf-8')
                    out_path = os.path.join(output_dir, f"{work_name}_matches.csv")
                    batch.append((work_name, out_path, raw))
                    submitted += 1
                    if len(batch) >= self.batch_size:
                        await _flush(batch)
                        batch = []
                        if submitted % 500 == 0:
                            print(f"  … dispatched {submitted} works (at member {base})")
                    if limit and submitted >= limit:
                        stop = True
                        break
                data = None  # free the member from memory before the next one
            if batch:
                await _flush(batch)

            noref_out.flush()
            with self._checkpoint_lock:
                if current_batch_processed:
                    processed_files.update(current_batch_processed)
                self.save_checkpoint(checkpoint_file, processed_files)
        finally:
            noref_out.close()
            if tar is not None:
                tar.close()

        # Single final aggregation + report (per-work outputs are already written).
        print(f"\n✓ Streaming complete! Dispatched {submitted} new work(s) this run "
              f"({len(processed_files)} total in checkpoint).")
        print(f"  of which without references (listed, not sent to the matcher): "
              f"{n_noref} -> {noref_path}")
        try:
            await asyncio.sleep(2)
            logging.info("Performing final aggregation of all stats files...")
            aggregate_stats = self._aggregate_all_stats(output_dir)
            self._print_aggregate_stats(aggregate_stats, output_dir)
            self._save_aggregate_stats_file(aggregate_stats, output_dir)
            generate_processing_report(output_dir, aggregate_stats)
            logging.info(f"✅ HTML report generated: {os.path.join(output_dir, 'processing_report.html')}")
        except Exception as e:
            logging.error(f"Error generating aggregate report: {e}")

    @staticmethod
    def load_checkpoint(checkpoint_file: str) -> Set[str]:
        """Load checkpoint with robust error handling"""
        if os.path.exists(checkpoint_file):
            try:
                with open(checkpoint_file, 'rb') as f:
                    data = pickle.load(f)
                    if isinstance(data, set):
                        logging.info(f"Loaded checkpoint: {len(data)} files already processed")
                        return data
                    elif isinstance(data, list):
                        logging.info(f"Loaded checkpoint (list): {len(data)} files already processed")
                        return set(data)
                    else:
                        logging.info(f"Invalid checkpoint format ({type(data)}), starting fresh")
                        return set()
            except (pickle.PickleError, EOFError, ValueError) as e:
                logging.error(f"Error loading checkpoint: {e}, starting fresh")
                # Backup corrupted checkpoint
                try:
                    backup_file = f"{checkpoint_file}.corrupted.{int(time.time())}"
                    os.rename(checkpoint_file, backup_file)
                    logging.info(f"Corrupted checkpoint backed up to: {backup_file}")
                except Exception:
                    pass
                return set()
        
        logging.info("No checkpoint found, starting fresh")
        return set()

    def save_checkpoint(self, checkpoint_file: str, processed_files: Set[str]):
        """Thread-safe checkpoint saving with atomic writes"""
        temp_file = None
        
        try:
            # Create temp file with unique name
            temp_file = f"{checkpoint_file}.tmp.{os.getpid()}.{threading.get_ident()}"
            
            # Write to temp file
            with open(temp_file, 'wb') as f:
                pickle.dump(processed_files, f, protocol=pickle.HIGHEST_PROTOCOL)
            
            # Atomic operations for safety
            if os.path.exists(checkpoint_file):
                # On Unix: os.rename is atomic if on same filesystem
                # On Windows: need to remove first
                if os.name == 'nt':  # Windows
                    backup_file = f"{checkpoint_file}.backup"
                    try:
                        if os.path.exists(backup_file):
                            os.remove(backup_file)
                        # Copy current to backup
                        import shutil
                        shutil.copy2(checkpoint_file, backup_file)
                        # Remove original
                        os.remove(checkpoint_file)
                        # Rename temp to original
                        os.replace(temp_file, checkpoint_file)  # Atomic on all platforms
                        # Clean up backup
                        if os.path.exists(backup_file):
                            os.remove(backup_file)
                    except Exception as e:
                        logging.error(f"Windows atomic save failed: {e}")
                        raise
                else:  # Unix-like systems
                    os.rename(temp_file, checkpoint_file)
            else:
                os.rename(temp_file, checkpoint_file)
            
            temp_file = None  # Successfully saved
            
        except Exception as e:
            logging.error(f"Error saving checkpoint: {e}")
            # Clean up temp file if it exists
            if temp_file and os.path.exists(temp_file):
                try:
                    os.remove(temp_file)
                except Exception:
                    pass
            # Re-raise to alert caller
            raise  
    def compress_checkpoint(self, checkpoint_file: str, max_items: int = 10000):
            """Compress checkpoint if it grows too large"""
            try:
                processed_files = self.load_checkpoint(checkpoint_file)
                
                if len(processed_files) > max_items:
                    logging.info(
                        f"Checkpoint has {len(processed_files)} items, "
                        f"considering archiving older entries"
                    )
                    # Archive old checkpoint
                    archive_file = f"{checkpoint_file}.archive.{int(time.time())}"
                    with open(archive_file, 'wb') as f:
                        pickle.dump(processed_files, f)
                    logging.info(f"Archived large checkpoint to: {archive_file}")
                    
            except Exception as e:
                logging.error(f"Error compressing checkpoint: {e}")
    def get_processing_stats(self, checkpoint_file: str) -> Dict[str, Any]:
        """Get statistics about processing progress"""
        if not os.path.exists(checkpoint_file):
            return {
                'processed_files': 0,
                'checkpoint_exists': False
            }
        
        try:
            processed_files = self.load_checkpoint(checkpoint_file)
            return {
                'processed_files': len(processed_files),
                'checkpoint_exists': True,
                'checkpoint_size_bytes': os.path.getsize(checkpoint_file)
            }
        except Exception as e:
            logging.error(f"Error getting stats: {e}")
            return {
                'processed_files': 0,
                'checkpoint_exists': True,
                'error': str(e)
            }

    def reset_checkpoint(self, checkpoint_file: str) -> bool:
        """Reset checkpoint - use with caution"""
        try:
            if os.path.exists(checkpoint_file):
                backup_file = f"{checkpoint_file}.reset_backup.{int(time.time())}"
                os.rename(checkpoint_file, backup_file)
                logging.info(f"Checkpoint reset. Backup saved to: {backup_file}")
                return True
            else:
                logging.info("No checkpoint to reset")
                return False
        except Exception as e:
            logging.error(f"Error resetting checkpoint: {e}")
            return False

    async def process_directory_with_resume(self, input_dir: str, output_dir: str,
                                     threshold: int = 26,
                                     checkpoint_file: Optional[str] = None,
                                     force_restart: bool = False):
        """
        Process directory with automatic resume capability

        Args:
            input_dir: Input directory path
            output_dir: Output directory path
            threshold: Matching threshold
            checkpoint_file: Checkpoint path (defaults to one inside output_dir)
            force_restart: If True, ignore existing checkpoint and start fresh
        """
        checkpoint_file = self._default_checkpoint_path(output_dir, checkpoint_file)

        # Show current progress (reset is handled inside process_directory)
        if not force_restart:
            stats = self.get_processing_stats(checkpoint_file)
            if stats['checkpoint_exists']:
                logging.info(f"Resuming from checkpoint: {stats['processed_files']} files already processed")

        # Process (await the coroutine — previously this was never awaited, so
        # process_directory silently did nothing).
        await self.process_directory(input_dir, output_dir, threshold,
                                     checkpoint_file, force_restart=force_restart)

    def _read_stats_file(self, stats_file: str) -> Dict:
        """
        Read per-file stats. Prefers the machine-readable JSON sidecar written
        alongside the .txt; only falls back to brittle regex parsing of the
        human-readable text when the JSON is absent (older outputs).
        """
        stats = new_stats_dict(include_grobid=True)

        # Fast path: JSON sidecar (robust, no regex).
        json_file = os.path.splitext(stats_file)[0] + '.json'
        if os.path.exists(json_file):
            try:
                with open(json_file, 'r', encoding='utf-8') as f:
                    loaded = json.load(f)
                if isinstance(loaded, dict):
                    stats.update(loaded)
                    return stats
            except Exception as e:
                logging.debug(f"Could not read stats JSON {json_file}, "
                              f"falling back to text parse: {e}")

        try:
            with open(stats_file, 'r', encoding='utf-8') as f:
                content = f.read()
                total_match = re.search(r'Total references processed:\s*(\d+)', content)
                if total_match:
                    refs = int(total_match.group(1))
                    if refs > 0:
                        logging.debug(f"Reading {os.path.basename(stats_file)}: {refs} refs")
                else:
                    logging.warning(f"Could not find 'Total references' in {stats_file}")
                # Parse basic stats
                total_match = re.search(r'Total references processed:\s*(\d+)', content)
                matches_match = re.search(r'Total matches found:\s*(\d+)', content)
                errors_match = re.search(r'Processing errors:\s*(\d+)', content)
                
                if total_match:
                    stats['total_references'] = int(total_match.group(1))
                if matches_match:
                    stats['matches_found'] = int(matches_match.group(1))
                if errors_match:
                    stats['errors'] = int(errors_match.group(1))
                
                # Parse ALL coverage breakdown fields
                refs_author_match = re.search(r'References with author:\s*(\d+)', content)
                refs_title_match = re.search(r'References with title:\s*(\d+)', content)
                refs_doi_match = re.search(r'References with DOI:\s*(\d+)', content)
                refs_year_match = re.search(r'References with year:\s*(\d+)', content)
                refs_volume_match = re.search(r'References with volume:\s*(\d+)', content)
                refs_page_match = re.search(r'References with page:\s*(\d+)', content)
                
                if refs_author_match:
                    stats['refs_with_author'] = int(refs_author_match.group(1))
                if refs_title_match:
                    stats['refs_with_title'] = int(refs_title_match.group(1))
                if refs_doi_match:
                    stats['refs_with_doi'] = int(refs_doi_match.group(1))
                if refs_year_match:
                    stats['refs_with_year'] = int(refs_year_match.group(1))
                if refs_volume_match:
                    stats['refs_with_volume'] = int(refs_volume_match.group(1))
                if refs_page_match:
                    stats['refs_with_page'] = int(refs_page_match.group(1))
                
                # Parse field match statistics
                author_matches_match = re.search(r'Author exact matches:\s*(\d+)', content)
                year_exact_match = re.search(r'Year exact matches:\s*(\d+)', content)
                year_adjacent_match = re.search(r'Year adjacent matches.*?:\s*(\d+)', content)
                title_exact_match = re.search(r'Title exact matches:\s*(\d+)', content)
                title_fuzzy_match = re.search(r'Title fuzzy matches:\s*(\d+)', content)
                volume_matches_match = re.search(r'Volume matches:\s*(\d+)', content)
                page_matches_match = re.search(r'Page matches:\s*(\d+)', content)
                
                if author_matches_match:
                    stats['author_exact_matches'] = int(author_matches_match.group(1))
                if year_exact_match:
                    stats['year_exact_matches'] = int(year_exact_match.group(1))
                if year_adjacent_match:
                    stats['year_adjacent_matches'] = int(year_adjacent_match.group(1))
                if title_exact_match:
                    stats['title_exact_matches'] = int(title_exact_match.group(1))
                if title_fuzzy_match:
                    stats['title_fuzzy_matches'] = int(title_fuzzy_match.group(1))
                if volume_matches_match:
                    stats['volume_matches'] = int(volume_matches_match.group(1))
                if page_matches_match:
                    stats['page_matches'] = int(page_matches_match.group(1))
                
                # Parse query type distribution
                query_section_start = content.find('Query Type Distribution:')
                if query_section_start != -1:
                    remaining_text = content[query_section_start:]
                    
                    next_section = re.search(r'\n\n[A-Z]|\nTimestamp:', remaining_text)
                    if next_section:
                        query_section_text = remaining_text[:next_section.start()]
                    else:
                        query_section_text = remaining_text
                    
                    query_lines = query_section_text.split('\n')
                    
                    for line in query_lines:
                        match = re.search(r'^\s*([a-z_]+):\s*(\d+)', line)
                        if match:
                            query_type = match.group(1)
                            count = int(match.group(2))
                            stats['query_types'][query_type] = count

                # Parse Grobid statistics
                grobid_fallbacks_match = re.search(r'Grobid fallback attempts:\s*(\d+)', content)
                grobid_successes_match = re.search(r'Successful matches after Grobid:\s*(\d+)', content)
                doi_matches_match = re.search(r'DOI matches:\s*(\d+)', content)

                if grobid_fallbacks_match:
                    stats['grobid_fallbacks'] = int(grobid_fallbacks_match.group(1))
                if grobid_successes_match:
                    stats['grobid_successes'] = int(grobid_successes_match.group(1))
                if doi_matches_match:
                    stats['doi_matches'] = int(doi_matches_match.group(1))

        except Exception as e:
            logging.info(f"Error reading stats file {stats_file}: {e}")
            import traceback
            logging.debug(traceback.format_exc())
        
        return stats
    
    def _merge_stats(self, aggregate: Dict, file_stats: Dict):
        """
        FIXED: Merge file stats into aggregate stats
        Now includes query types and author statistics
        """
        aggregate['total_references'] += file_stats.get('total_references', 0)
        aggregate['matches_found'] += file_stats.get('matches_found', 0)
        aggregate['errors'] += file_stats.get('errors', 0)
        
        # Merge coverage stats
        aggregate['refs_with_author'] += file_stats.get('refs_with_author', 0)
        aggregate['refs_with_title'] += file_stats.get('refs_with_title', 0)
        aggregate['refs_with_doi'] += file_stats.get('refs_with_doi', 0)
        aggregate['refs_with_year'] += file_stats.get('refs_with_year', 0)     
        aggregate['refs_with_volume'] += file_stats.get('refs_with_volume', 0)   
        aggregate['refs_with_page'] += file_stats.get('refs_with_page', 0)       
        
        # Merge match stats
        aggregate['author_exact_matches'] += file_stats.get('author_exact_matches', 0)
        aggregate['year_exact_matches'] += file_stats.get('year_exact_matches', 0)      
        aggregate['year_adjacent_matches'] += file_stats.get('year_adjacent_matches', 0) 
        aggregate['title_exact_matches'] += file_stats.get('title_exact_matches', 0)   
        aggregate['title_fuzzy_matches'] += file_stats.get('title_fuzzy_matches', 0)    
        aggregate['volume_matches'] += file_stats.get('volume_matches', 0)              
        aggregate['page_matches'] += file_stats.get('page_matches', 0)                  
        aggregate['doi_matches'] += file_stats.get('doi_matches', 0)                    

        # Merge Grobid stats
        aggregate['grobid_fallbacks'] += file_stats.get('grobid_fallbacks', 0)
        aggregate['grobid_successes'] += file_stats.get('grobid_successes', 0)

        # Merge query types
        for qtype, count in file_stats.get('query_types', {}).items():
            aggregate['query_types'][qtype] = aggregate['query_types'].get(qtype, 0) + count
    def validate_all_outputs(self, output_dir: str) -> dict:
        """
        Validate ALL output files after processing.
        Returns dict with validation results.
        """
        
        results = {
            'total_files': 0,
            'valid_files': 0,
            'failed_files': []
        }
        
        # Find all CSV files
        csv_files = glob(os.path.join(output_dir, "*_matches.csv"))
        results['total_files'] = len(csv_files)
        
        for csv_file in csv_files:
            basename = os.path.basename(csv_file).replace("_matches.csv", "")
            stats_file = csv_file.replace("_matches.csv", "_matches_stats.txt")
            
            # Quick validation
            is_valid = True
            reason = None
            
            # Check stats file exists
            if not os.path.exists(stats_file):
                is_valid = False
                reason = "Missing stats"
            # Check CSV size
            elif os.path.getsize(csv_file) < 100:
                is_valid = False
                reason = "Empty CSV"
            # Check stats size
            elif os.path.getsize(stats_file) < 500:
                is_valid = False
                reason = "Stats too small"
            # Check for 0 references in stats
            else:
                try:
                    with open(stats_file, 'r', encoding='utf-8') as f:
                        content = f.read()
                    if "Total references processed: 0" in content:
                        is_valid = False
                        reason = "0 references"
                except OSError:
                    is_valid = False
                    reason = "Stats unreadable"
            
            if is_valid:
                results['valid_files'] += 1
            else:
                results['failed_files'].append((basename, reason))
                logging.warning(f"Failed validation: {basename} - {reason}")
        
        return results
    def _aggregate_all_stats(self, output_dir: str) -> Dict:
            """
            Aggregate ALL stats files in directory (not just checkpointed ones).
            This fixes the race condition by rescanning the directory.
            """
            
            # Initialize aggregate stats
            aggregate_stats = new_stats_dict(include_grobid=True, include_files=True)

            # Scan ALL stats files in directory
            stats_files = glob(os.path.join(output_dir, "*_matches_stats.txt"))
            
            logging.info(f"Aggregating {len(stats_files)} stats files from {output_dir}")
            
            for stats_file in stats_files:
                
                aggregate_stats['total_files_attempted'] += 1 
                                
                try:
                    file_stats = self._read_stats_file(stats_file)
                                    
                    # Only count files with actual references (skip empty files)
                    if file_stats.get('total_references', 0) > 0:
                        self._merge_stats(aggregate_stats, file_stats)
                        aggregate_stats['files_processed'] += 1
                        logging.debug(f"Aggregated {os.path.basename(stats_file)}: "
                                f"{file_stats.get('total_references', 0)} refs, "
                                f"{file_stats.get('matches_found', 0)} matches")
                    else:
                        aggregate_stats['empty_files'] += 1 
                        logging.debug(f"Skipping empty file: {os.path.basename(stats_file)}")
                                        
                except Exception as e:
                    logging.error(f"Error reading {os.path.basename(stats_file)}: {e}")
                    aggregate_stats['files_with_errors'] += 1
            
            logging.info(f"Aggregation complete: {aggregate_stats['files_processed']} files, "
                        f"{aggregate_stats['total_references']} refs, "
                        f"{aggregate_stats['matches_found']} matches")
            
            return aggregate_stats
    def _print_aggregate_stats(self, stats: Dict, output_dir: str):
        """Print aggregate statistics"""
        total = stats.get('total_references', 0)
        matches = stats.get('matches_found', 0)
        errors = stats.get('errors', 0)
        files_processed = stats.get('files_processed', 0)
        percentage = (matches / total * 100) if total > 0 else 0.0
        
        print(f"\n{'='*70}")
        print(f"📊 AGGREGATE STATISTICS FOR ALL FILES")
        print(f"{'='*70}")
        print(f"Files processed: {files_processed}")
        print(f"Total references: {total}")
        print(f"Total matches: {matches}")
        print(f"Processing errors: {errors}")
        print(f"Match rate: {percentage:.2f}%")
        
        if stats.get('refs_with_author', 0) > 0:
            author_percentage = (stats['author_exact_matches'] / stats['refs_with_author'] * 100)
            print(f"\nAuthor statistics:")
            print(f"  References with author: {stats['refs_with_author']}")
            print(f"  Author exact matches: {stats['author_exact_matches']} ({author_percentage:.1f}%)")
        
        if stats.get('query_types'):
            print(f"\nQuery type distribution:")
            total_query = sum(stats['query_types'].values())
            for qtype, count in sorted(stats['query_types'].items(), key=lambda x: x[1], reverse=True):
                qtype_percentage = (count / total_query * 100) if total_query > 0 else 0
                print(f"  {qtype}: {count} ({qtype_percentage:.1f}%)")
        
        print(f"{'='*70}\n")

    def _save_aggregate_stats_file(self, stats: Dict, output_dir: str):
        """Save comprehensive aggregate stats to file with all field statistics"""
        stats_file = os.path.join(output_dir, 'aggregate_stats.txt')
    
        try:
            total = stats.get('total_references', 0)
            matches = stats.get('matches_found', 0)
            errors = stats.get('errors', 0)
            files_processed = stats.get('files_processed', 0)
            percentage = (matches / total * 100) if total > 0 else 0.0
        
            with open(stats_file, 'w', encoding='utf-8') as f:
                f.write(f"Aggregate Processing Statistics\n")
                f.write(f"{'='*50}\n")
                f.write(f"Files processed: {files_processed}\n")
                f.write(f"Total references: {total}\n")
                f.write(f"Total matches: {matches}\n")
                f.write(f"Processing errors: {errors}\n")
                f.write(f"Match percentage: {percentage:.2f}%\n")
            
                # Coverage Breakdown (ALL fields)
                f.write(f"\nCoverage Breakdown:\n")
                f.write(f"{'─'*50}\n")
                
                refs_with_doi = stats.get('refs_with_doi', 0)
                refs_with_title = stats.get('refs_with_title', 0)
                refs_with_author = stats.get('refs_with_author', 0)
                refs_with_year = stats.get('refs_with_year', 0)
                refs_with_volume = stats.get('refs_with_volume', 0)
                refs_with_page = stats.get('refs_with_page', 0)
                
                f.write(f"References with DOI: {refs_with_doi}")
                if total > 0:
                    f.write(f" ({refs_with_doi/total*100:.1f}%)\n")
                else:
                    f.write("\n")
                    
                f.write(f"References with title: {refs_with_title}")
                if total > 0:
                    f.write(f" ({refs_with_title/total*100:.1f}%)\n")
                else:
                    f.write("\n")
                    
                f.write(f"References with author: {refs_with_author}")
                if total > 0:
                    f.write(f" ({refs_with_author/total*100:.1f}%)\n")
                else:
                    f.write("\n")
                    
                f.write(f"References with year: {refs_with_year}")
                if total > 0:
                    f.write(f" ({refs_with_year/total*100:.1f}%)\n")
                else:
                    f.write("\n")
                    
                f.write(f"References with volume: {refs_with_volume}")
                if total > 0:
                    f.write(f" ({refs_with_volume/total*100:.1f}%)\n")
                else:
                    f.write("\n")
                    
                f.write(f"References with page: {refs_with_page}")
                if total > 0:
                    f.write(f" ({refs_with_page/total*100:.1f}%)\n")
                else:
                    f.write("\n")
                
                # Field Match Statistics (ALL fields)
                f.write(f"\nField Match Statistics:\n")
                f.write(f"{'─'*50}\n")
                
                # DOI matches
                doi_matches = stats.get('doi_matches', 0)
                f.write(f"DOI matches: {doi_matches}")
                if refs_with_doi > 0:
                    doi_pct = (doi_matches / refs_with_doi * 100)
                    f.write(f" ({doi_pct:.1f}% of refs with DOI)\n")
                else:
                    f.write("\n")
                
                # Author matches
                author_exact_matches = stats.get('author_exact_matches', 0)
                f.write(f"Author exact matches: {author_exact_matches}")
                if refs_with_author > 0:
                    author_pct = (author_exact_matches / refs_with_author * 100)
                    f.write(f" ({author_pct:.1f}% of refs with author)\n")
                else:
                    f.write("\n")
                
                # Year matches
                year_exact_matches = stats.get('year_exact_matches', 0)
                year_adjacent_matches = stats.get('year_adjacent_matches', 0)
                year_total_matches = year_exact_matches + year_adjacent_matches
                f.write(f"Year exact matches: {year_exact_matches}\n")
                f.write(f"Year adjacent matches (±1): {year_adjacent_matches}\n")
                f.write(f"Year total matches: {year_total_matches}")
                if refs_with_year > 0:
                    year_pct = (year_total_matches / refs_with_year * 100)
                    f.write(f" ({year_pct:.1f}% of refs with year)\n")
                else:
                    f.write("\n")
                
                # Title matches
                title_exact_matches = stats.get('title_exact_matches', 0)
                title_fuzzy_matches = stats.get('title_fuzzy_matches', 0)
                title_total_matches = title_exact_matches + title_fuzzy_matches
                f.write(f"Title exact matches: {title_exact_matches}\n")
                f.write(f"Title fuzzy matches: {title_fuzzy_matches}\n")
                f.write(f"Title total matches: {title_total_matches}")
                if refs_with_title > 0:
                    title_pct = (title_total_matches / refs_with_title * 100)
                    f.write(f" ({title_pct:.1f}% of refs with title)\n")
                else:
                    f.write("\n")
                
                # Volume matches
                volume_matches = stats.get('volume_matches', 0)
                f.write(f"Volume matches: {volume_matches}")
                if refs_with_volume > 0:
                    volume_pct = (volume_matches / refs_with_volume * 100)
                    f.write(f" ({volume_pct:.1f}% of refs with volume)\n")
                else:
                    f.write("\n")
                
                # Page matches
                page_matches = stats.get('page_matches', 0)
                f.write(f"Page matches: {page_matches}")
                if refs_with_page > 0:
                    page_pct = (page_matches / refs_with_page * 100)
                    f.write(f" ({page_pct:.1f}% of refs with page)\n")
                else:
                    f.write("\n")
                
                # Query Type Distribution
                if stats.get('query_types'):
                    f.write(f"\nQuery Type Distribution:\n")
                    f.write(f"{'─'*50}\n")
                    total_query = sum(stats['query_types'].values())
                    for qtype, count in sorted(stats['query_types'].items(), key=lambda x: x[1], reverse=True):
                        qtype_percentage = (count / total_query * 100) if total_query > 0 else 0
                        f.write(f"  {qtype}: {count} ({qtype_percentage:.1f}%)\n")
                
                # Field Contribution to Matches
                if matches > 0:
                    f.write(f"\nField Contribution to Matches:\n")
                    f.write(f"{'─'*50}\n")
                    
                    if doi_matches > 0:
                        doi_contrib = (doi_matches / matches * 100)
                        f.write(f"DOI: {doi_contrib:.1f}% of all matches\n")
                        
                    if author_exact_matches > 0:
                        author_contrib = (author_exact_matches / matches * 100)
                        f.write(f"Author: {author_contrib:.1f}% of all matches\n")
                        
                    if year_total_matches > 0:
                        year_contrib = (year_total_matches / matches * 100)
                        f.write(f"Year: {year_contrib:.1f}% of all matches\n")
                        
                    if title_total_matches > 0:
                        title_contrib = (title_total_matches / matches * 100)
                        f.write(f"Title: {title_contrib:.1f}% of all matches\n")
                        
                    if volume_matches > 0:
                        volume_contrib = (volume_matches / matches * 100)
                        f.write(f"Volume: {volume_contrib:.1f}% of all matches\n")
                        
                    if page_matches > 0:
                        page_contrib = (page_matches / matches * 100)
                        f.write(f"Page: {page_contrib:.1f}% of all matches\n")
            
                f.write(f"\nTimestamp: {datetime.now().isoformat()}\n")
        
            logging.info(f"Aggregate statistics saved to: {stats_file}")
        
        except Exception as e:
            logging.error(f"Error writing aggregate stats file: {e}")

def batch_process_with_recovery(input_dir: str, output_dir: str, 
                                threshold: int = 26, 
                                use_grobid: bool = False,
                                batch_size: int = 3,
                                checkpoint_interval: int = 10,
                                error_threshold: int = 10):  
    """
    Convenient wrapper for batch processing with automatic recovery
    """
    try:
        # Initialize processor
        processor = ReferenceProcessor(
            use_grobid=use_grobid
        )
        
        # Initialize batch processor
        batch_processor = BatchProcessor(
        reference_processor=processor,
        batch_size=batch_size,
        pause_duration=DEFAULT_CONFIG.default_pause_duration,
        error_threshold=error_threshold,
        use_doi=True,
        checkpoint_interval=checkpoint_interval
        )
        
        # Process with resume capability (the method is async; drive it with
        # asyncio.run from this synchronous convenience wrapper).
        asyncio.run(batch_processor.process_directory_with_resume(
            input_dir=input_dir,
            output_dir=output_dir,
            threshold=threshold,
            force_restart=False
        ))
        
        # Print final stats (checkpoint now lives inside the output dir)
        checkpoint_path = os.path.join(output_dir, 'processing_checkpoint.pkl')
        stats = batch_processor.get_processing_stats(checkpoint_path)
        logging.info(f"Processing complete. Total files processed: {stats['processed_files']}")
        
        if use_grobid:
            logging.info(f"Grobid fallbacks used: {processor.grobid_fallback_count}")
            
    except KeyboardInterrupt:
        logging.info("Processing interrupted by user. Progress has been saved.")
    except Exception as e:
        logging.error(f"Batch processing failed: {e}")
        raise


async def process_single(processor: ReferenceProcessor, input_file: str, output_file: str = None, 
                  threshold: int = 26, use_doi: bool = True):
    """FIXED: Added file validation and use_doi parameter"""
    if not os.path.exists(input_file):
        raise FileNotFoundError(f"Input file '{input_file}' does not exist.")

    if output_file is None:
        base_name = os.path.splitext(os.path.basename(input_file))[0]
        output_file = f"{base_name}_matches_GS.csv"

    print(f"Processing file: {input_file}")
    print(f"Output file: {output_file}")
    print(f"Using DOI: {'Yes' if use_doi else 'No'}")
    
    try:
        await processor.process_file(input_file, output_file, threshold, use_doi)

        print("Processing completed successfully!")
    except Exception as e:
        logging.error(f"Error processing file: {e}")
        raise


async def main():
    """FIXED: Enhanced argument parsing and validation"""
    # Load the .env as early as possible so its values can act as the argparse
    # defaults. Precedence: explicit CLI flag > real env var > .env > hardcoded.
    pre_parser = argparse.ArgumentParser(add_help=False)
    pre_parser.add_argument('--env-file', default=os.environ.get('ENV_FILE'))
    pre_args, _ = pre_parser.parse_known_args()
    if pre_args.env_file:
        load_dotenv(pre_args.env_file, override=False)
    else:
        # Auto-discovery: first the CWD (and parent dirs), then next to the script.
        if not load_dotenv(find_dotenv(usecwd=True), override=False):
            load_dotenv(override=False)

    parser = argparse.ArgumentParser(
        description='Process references from Crossref JSON or TEI XML files',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    parser.add_argument('--env-file', default=os.environ.get('ENV_FILE'),
                       help='Path to the .env file to load (default: auto-discovery)')
    parser.add_argument('input', help='Path to input file or directory')
    parser.add_argument('--endpoint', default=_env('SPARQL_ENDPOINT', DEFAULT_SPARQL_ENDPOINT),
                       help='OpenCitations Meta SPARQL endpoint URL')
    parser.add_argument('--max-concurrent-references', type=int,
                       default=_env('MAX_CONCURRENT_REFERENCES', 10, int),
                       help='Number of references processed in parallel')
    parser.add_argument('--batch', '-b', action='store_true', 
                       help='Process all files in the input directory')
    parser.add_argument('--output', '-o', 
                       help='Output file (single) or directory (batch)')
    parser.add_argument('--threshold', '-t', type=int, default=_env('THRESHOLD', 26, int),
                       help='Matching score threshold')
    parser.add_argument('--use-grobid', action='store_true', default=_env_bool('USE_GROBID', False),
                       help='Enable Grobid for unstructured references')
    parser.add_argument('--grobid-config', type=str, default=_env('GROBID_CONFIG_PATH', None),
                       help='Path to Grobid config file')
    parser.add_argument('--use-doi', action='store_true', default=_env_bool('USE_DOI', True),
                       help='Use DOI in queries (default: True)')
    parser.add_argument('--no-doi', dest='use_doi', action='store_false',
                       help='Disable DOI usage in queries')
    parser.add_argument('--timeout', type=int, default=_env('TIMEOUT', DEFAULT_TIMEOUT, int),
                       help='SPARQL query timeout in seconds')
    parser.add_argument('--max-retries', type=int, default=_env('MAX_RETRIES', DEFAULT_MAX_RETRIES, int),
                       help='Maximum number of retries for failed queries')
    parser.add_argument('--batch-size', type=int, default=_env('BATCH_SIZE', 3, int),
                       help='Number of files to process in each batch')
    parser.add_argument('--pause-duration', type=int, default=_env('PAUSE_DURATION', 0, int),
                       help='Pause between batches in seconds (default 0; with --batch-size 1 '
                            'the pause is applied after every single file/work)')
    parser.add_argument('--error-threshold', type=int, default=_env('ERROR_THRESHOLD', 10, int),
                    help='Maximum server errors before stopping (default: 10)')
    parser.add_argument('--log-level', type=str,
                       choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'],
                       default=_env('LOG_LEVEL', 'INFO').upper(),
                       help='Logging level')
    parser.add_argument('--rate-limit', type=float, default=_env('RATE_LIMIT', 2.5, float),
                       help='Requests per second (default: 2.5)')
    parser.add_argument('--burst-size', type=int, default=_env('BURST_SIZE', 10, int),
                       help='Maximum concurrent requests (default: 10)')
    parser.add_argument('--no-threshold-adjustment', dest='threshold_adjustment',
                       action='store_false',
                       default=_env_bool('THRESHOLD_ADJUSTMENT', True),
                       help='Enforce the raw threshold instead of lowering it to '
                            '90%% when a score is close (see MatcherConfig).')
    parser.add_argument('--query-cache-size', type=int,
                       default=_env('QUERY_CACHE_SIZE', 50_000, int),
                       help='Max SPARQL results kept in memory and reused when the exact '
                            'same query is issued again (e.g. by the GROBID and '
                            '"without year" passes). Does not change results. 0 = off.')
    parser.add_argument('--author-view', default=_env('AUTHOR_VIEW', ''),
                       help='QLever materialized view (columns name, br) used by the author '
                            'queries instead of the familyName/isHeldBy/isDocumentContextFor '
                            'chain; same results, faster on common surnames. Local QLever only.')
    parser.add_argument('--author-title-view', default=_env('AUTHOR_TITLE_VIEW', ''),
                       help='QLever materialized view (columns name, br, title) used by the '
                            'author+title query; same results. Local QLever only.')
    parser.add_argument('--volume-view', default=_env('VOLUME_VIEW', ''),
                       help='QLever materialized view (columns vol, br) used by the year+author+volume '
                            'query; same results. Local QLever only.')
    parser.add_argument('--volume-page-view', default=_env('VOLUME_PAGE_VIEW', ''),
                       help='QLever materialized view (columns vol, page, br, embodiment) used by the '
                            'year+volume+page query; same results. Local QLever only.')
    parser.add_argument('--author-page-view', default=_env('AUTHOR_PAGE_VIEW', ''),
                       help='QLever materialized view (columns name, page, br, embodiment) used by the '
                            'year+author+page query; same results. Local QLever only.')
    parser.add_argument('--skip-initial-surnames', action='store_true',
                       default=_env_bool('SKIP_INITIAL_SURNAMES', False),
                       help='No author queries when the surname is just an initial ("A.", "C.S."): '
                            'they cost time and found nothing on a sample of the dump.')
    parser.add_argument('--surname-block-min', type=int, default=_env('SURNAME_BLOCK_MIN', 0, int),
                       help='author_title from a local copy of the surname\'s block of the author-title '
                            'view for surnames with at least this many rows (e.g. 100000; 0 = off). '
                            'Same results, much faster on common surnames. Needs --author-title-view.')
    parser.add_argument('--grobid-page', action='store_true', default=_env_bool('GROBID_PAGE', False),
                       help="GROBID's starting page fills an empty Crossref page (changes results: "
                            "a few more matches on a dump sample).")
    parser.add_argument('--no-title-partial-ratio', action='store_true',
                       default=_env_bool('NO_TITLE_PARTIAL_RATIO', False),
                       help='Title similarity without partial_ratio (changes results: on the paper\'s '
                            'held-out it removes matches to very short Meta titles such as "Preface").')
    parser.add_argument('--validate-output', action='store_true',
                       default=_env_bool('VALIDATE_OUTPUT', False),
                       help='After each file, check that its output CSV/stats are not '
                            'near-empty and re-process it once if they are. Off by default: '
                            'files with 0 references or 0 matches also produce a near-empty '
                            'CSV and would be processed twice.')
    parser.add_argument('--force-restart', action='store_true',
                       help='Ignore any existing checkpoint in the output directory '
                            'and reprocess every file from scratch (batch mode).')
    parser.add_argument('--dump', action='store_true',
                       help='Treat the input as a Crossref DUMP ({"items":[...]}) — '
                            'a .json file or a .tar.gz of such files — expanding each '
                            'work into the matcher input format and batch-processing it.')
    parser.add_argument('--limit', type=int, default=0,
                       help='With --dump, process only the first N works (0 = all). '
                            'Handy for a quick test on a huge dump.')
    parser.add_argument('--bulk', action='store_true',
                       help='Bulk DOI mode (separate module bulk_doi.py): extract every '
                            'reference DOI from a dump and batch-check their existence in '
                            'Meta (fast, scalable — thousands of DOIs per request). '
                            'Writes matched/unmatched DOIs + the no-DOI residual. '
                            'Implies a dump input; does not use the matcher or GROBID.')
    parser.add_argument('--bulk-chunk-size', type=int, default=2000,
                       help='With --bulk: DOIs per SPARQL request (default: 2000).')
    parser.add_argument('--bulk-max-per-min', type=int, default=170,
                       help='With --bulk: request ceiling per minute (default: 170; '
                            'the endpoint allows 180).')
    parser.add_argument('--bulk-authors', action='store_true',
                       help="With --bulk: also ask Meta for the works' author surnames "
                            'and compare them with the surname in the reference. The DOI '
                            'verdict is unchanged — a mismatching surname never demotes a '
                            'DOI Meta holds; it only flags the case for inspection in '
                            'discordant_authors.tsv. Same single pass, chunk capped at '
                            '1000, roughly 3x the time and 7x the bandwidth.')
    parser.add_argument('--bulk-same-as', metavar='MATCHER_OUTPUT_DIR',
                       help='With --bulk: process ONLY the works the matcher already '
                            'completed in MATCHER_OUTPUT_DIR (e.g. a previous --dump run) '
                            'and write references_index.csv, so the two methods can be '
                            'compared with compare_bulk_matcher.py.')
    args = parser.parse_args()
    log_level = getattr(logging, args.log_level, logging.INFO)
    setup_logging(log_level=log_level)
    logging.info(
        f"⚙️  Effective config: endpoint={args.endpoint} | "
        f"max_concurrent_references={args.max_concurrent_references} | "
        f"rate_limit={args.rate_limit} req/s | burst_size={args.burst_size} | "
        f"threshold={args.threshold} | "
        f"threshold_adjustment={'on' if args.threshold_adjustment else 'off'}"
    )
    # Validation
    if not os.path.exists(args.input):
        parser.error(f"Input path does not exist: {args.input}")
        
    is_tar = args.input.endswith('.tar.gz')
    if args.dump or args.bulk:
        # --dump / --bulk take a dump .json file or a .tar.gz archive of dump files.
        if not os.path.isfile(args.input):
            parser.error("--dump/--bulk expect a dump .json file or a .tar.gz archive")
    else:
        if args.batch and not (os.path.isdir(args.input) or is_tar):
            parser.error("Input must be a directory or a .tar.gz archive when using --batch")

        if not args.batch and (os.path.isdir(args.input) or is_tar):
            parser.error("Input appears to be a directory or archive. Use --batch for directory processing")

    # Threshold validation
    if args.threshold < 0 or args.threshold > 100:
        parser.error("Threshold must be between 0 and 100")

    # --bulk: fast DOI-existence pipeline. Lives in the separate bulk_doi module and
    # needs neither the matcher nor GROBID, so dispatch here before building either.
    if args.bulk:
        if not os.path.isfile(args.input):
            parser.error("--bulk expects a dump .json file or a .tar.gz archive")
        from bulk_doi import run_bulk, load_works_from_matcher_dir
        works_filter = None
        if args.bulk_same_as:
            if not os.path.isdir(args.bulk_same_as):
                parser.error(f"--bulk-same-as: not a directory: {args.bulk_same_as}")
            works_filter = load_works_from_matcher_dir(args.bulk_same_as)
            if not works_filter:
                parser.error(f"--bulk-same-as: no completed works found in {args.bulk_same_as}")
        base = os.path.basename(
            args.input[:-len('.tar.gz')] if is_tar else os.path.splitext(args.input)[0])
        output_dir = args.output or f"{base}_bulk"
        await run_bulk(
            args.input, output_dir, endpoint=args.endpoint,
            limit=args.limit, chunk_size=args.bulk_chunk_size,
            max_per_min=args.bulk_max_per_min,
            works_filter=works_filter, ref_index=bool(args.bulk_same_as),
            authors=args.bulk_authors)
        return 0

    # Initialize processor
    processor = None

    # Initialize processor
    try:
        # 1. Create a config object first
        config = MatcherConfig()
        
        # 2. Update the config object with your arguments
        config.max_retries = args.max_retries
        config.default_timeout = args.timeout
        config.requests_per_second = args.rate_limit
        config.burst_size = args.burst_size
        config.max_concurrent_references = args.max_concurrent_references
        config.enable_threshold_adjustment = args.threshold_adjustment
        config.query_cache_size = args.query_cache_size
        config.author_view = args.author_view
        config.author_title_view = args.author_title_view
        config.volume_view = args.volume_view
        config.volume_page_view = args.volume_page_view
        config.author_page_view = args.author_page_view
        config.skip_initial_surnames = args.skip_initial_surnames
        config.surname_block_min = args.surname_block_min
        config.grobid_page = args.grobid_page
        config.title_partial_ratio = not args.no_title_partial_ratio
        for v, first in ((args.author_view, 'name'), (args.author_title_view, 'name'),
                         (args.author_page_view, 'name'), (args.volume_view, 'vol'),
                         (args.volume_page_view, 'vol')):
            if v:
                # a missing view would fail every query using it (each counted in
                # queries_failed): stop now instead
                check_view(args.endpoint or DEFAULT_SPARQL_ENDPOINT, v, first)
        # 3. Pass the configured object to the processor
        processor = ReferenceProcessor(
            use_grobid=args.use_grobid,
            grobid_config=args.grobid_config,
            endpoint=args.endpoint,
            config=config,  # <-- Pass the config here
            validate_output=args.validate_output,
        )
        
    except Exception as e:
        parser.error(f"Failed to initialize processor: {e}")
        return 1  # <-- Added this to force exit

    # Process files
    try:
        if args.dump:
            batch_processor = BatchProcessor(
                processor,
                batch_size=args.batch_size,
                pause_duration=args.pause_duration,
                error_threshold=args.error_threshold,
                use_doi=args.use_doi,
            )
            base = os.path.basename(
                args.input[:-len('.tar.gz')] if is_tar else os.path.splitext(args.input)[0])
            output_dir = args.output or f"{base}_processed"
            # Streaming: reads the dump one member at a time, never expanding the
            # whole thing to disk (a full Crossref dump is terabytes uncompressed).
            await batch_processor.process_dump(
                args.input, output_dir, args.threshold,
                force_restart=args.force_restart, limit=args.limit)
            if args.use_grobid:
                print(f"Total Grobid fallbacks performed: {processor.grobid_fallback_count}")
        elif args.batch:
            batch_processor = BatchProcessor(
            processor,
            batch_size=args.batch_size,
            pause_duration=args.pause_duration,
            error_threshold=args.error_threshold,
            use_doi=args.use_doi,
                )
            default_output = (args.input[:-len('.tar.gz')] if is_tar else args.input) + "_processed"
            output_dir = args.output or default_output
            await batch_processor.process_directory(
                args.input, output_dir, args.threshold,
                force_restart=args.force_restart)

            if args.use_grobid:
                print(f"Total Grobid fallbacks performed: {processor.grobid_fallback_count}")
        else:
            await process_single(
                processor, 
                args.input, 
                args.output, 
                args.threshold,
                args.use_doi
            )
            if args.use_grobid:
                print(f"Total Grobid fallbacks performed: {processor.grobid_fallback_count}")

        qc = processor.query_cache
        print(f"SPARQL queries sent to the endpoint: {qc.network_queries:,} | "
              f"served from cache: {qc.hits:,}")

    except KeyboardInterrupt:
        logging.info("Processing interrupted by user")
    except Exception as e:
        logging.error(f"Processing failed: {e}")
        return 1

    return 0

def generate_file_breakdown_box(stats: Dict, is_aggregate: bool) -> str:
    """Generate a visual breakdown box for file processing"""
    if not is_aggregate:
        return ""
    
    total_attempted = stats.get('total_files_attempted', 0)
    files_processed = stats.get('files_processed', 0)
    empty_files = stats.get('empty_files', 0)
    
    if total_attempted == 0:
        return ""
    
    success_percent = (files_processed / total_attempted * 100) if total_attempted > 0 else 0
    empty_percent = (empty_files / total_attempted * 100) if total_attempted > 0 else 0
    
    return f'''
        <div style="background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); 
                    padding: 25px; border-radius: 12px; margin: 20px 0; color: white;">
            <h3 style="margin: 0 0 15px 0; color: white;">📊 File Processing Breakdown</h3>
            <div style="display: grid; grid-template-columns: repeat(3, 1fr); gap: 15px;">
                <div style="background: rgba(255,255,255,0.2); padding: 15px; border-radius: 8px; text-align: center;">
                    <div style="font-size: 32px; font-weight: bold;">{total_attempted}</div>
                    <div style="font-size: 12px; opacity: 0.9;">TOTAL ATTEMPTED</div>
                </div>
                <div style="background: rgba(39,174,96,0.3); padding: 15px; border-radius: 8px; text-align: center;">
                    <div style="font-size: 32px; font-weight: bold;">{files_processed}</div>
                    <div style="font-size: 12px; opacity: 0.9;">WITH DATA ({success_percent:.1f}%)</div>
                </div>
                <div style="background: rgba(243,156,18,0.3); padding: 15px; border-radius: 8px; text-align: center;">
                    <div style="font-size: 32px; font-weight: bold;">{empty_files}</div>
                    <div style="font-size: 12px; opacity: 0.9;">EMPTY SOURCE ({empty_percent:.1f}%)</div>
                </div>
            </div>
            <div style="margin-top: 15px; padding: 12px; background: rgba(255,255,255,0.1); 
                        border-radius: 6px; font-size: 13px;">
                <strong>ℹ️ Note:</strong> Empty files have 0 references in the source data (not processing failures)
            </div>
        </div>'''
def generate_processing_report(output_dir: str, stats: Dict):
    """Generate enhanced HTML report with all field statistics"""
    
    report_file = os.path.join(output_dir, "processing_report.html")
    
    # Determine report type
    is_aggregate = stats.get('files_processed', 0) > 1
    files_count = stats.get('files_processed', 1)
    total_attempted = stats.get('total_files_attempted', files_count)
    title_suffix = f" - {files_count}/{total_attempted} Files" if is_aggregate else ""
    
    # Calculate basic percentages
    total_refs = stats.get('total_references', 0)
    matches = stats.get('matches_found', 0)
    errors = stats.get('errors', 0)
    match_rate = (matches / total_refs * 100) if total_refs > 0 else 0
    
    # Calculate field statistics
    def calc_field_stats(refs_with_field, field_matches):
        if refs_with_field > 0:
            coverage = (refs_with_field / total_refs * 100) if total_refs > 0 else 0
            match_rate = (field_matches / refs_with_field * 100)
            contribution = (field_matches / matches * 100) if matches > 0 else 0
            return coverage, match_rate, contribution
        return 0, 0, 0
    
    # DOI stats
    refs_with_doi = stats.get('refs_with_doi', 0)
    doi_matches = stats.get('doi_matches', 0)
    doi_coverage, doi_match_rate, doi_contribution = calc_field_stats(refs_with_doi, doi_matches)
    
    # Author stats
    refs_with_author = stats.get('refs_with_author', 0)
    author_matches = stats.get('author_exact_matches', 0)
    author_coverage, author_match_rate, author_contribution = calc_field_stats(refs_with_author, author_matches)
    
    # Title stats
    refs_with_title = stats.get('refs_with_title', 0)
    title_exact = stats.get('title_exact_matches', 0)
    title_fuzzy = stats.get('title_fuzzy_matches', 0)
    title_total = title_exact + title_fuzzy
    title_coverage, title_match_rate, title_contribution = calc_field_stats(refs_with_title, title_total)
    
    # Year stats
    refs_with_year = stats.get('refs_with_year', 0)
    year_exact = stats.get('year_exact_matches', 0)
    year_adjacent = stats.get('year_adjacent_matches', 0)
    year_total = year_exact + year_adjacent
    year_coverage, year_match_rate, year_contribution = calc_field_stats(refs_with_year, year_total)
    
    # Volume stats
    refs_with_volume = stats.get('refs_with_volume', 0)
    volume_matches = stats.get('volume_matches', 0)
    volume_coverage, volume_match_rate, volume_contribution = calc_field_stats(refs_with_volume, volume_matches)
    
    # Page stats
    refs_with_page = stats.get('refs_with_page', 0)
    page_matches = stats.get('page_matches', 0)
    page_coverage, page_match_rate, page_contribution = calc_field_stats(refs_with_page, page_matches)

    # Grobid stats
    grobid_fallbacks = stats.get('grobid_fallbacks', 0)
    grobid_successes = stats.get('grobid_successes', 0)
    grobid_success_rate = (grobid_successes / grobid_fallbacks * 100) if grobid_fallbacks > 0 else 0

    # Generate query type rows HTML
    query_type_rows_html = generate_query_type_rows(stats)
    
    # Generate aggregate stats link if applicable
    aggregate_stats_link = ''
    if is_aggregate:
        aggregate_stats_link = '<li><a href="aggregate_stats.txt">📊 <strong>Aggregate Stats</strong> - Text summary of all files</a></li>'
    
    # Generate files processed metadata
    files_metadata = ''
    if is_aggregate:
        total_attempted = stats.get('total_files_attempted', files_count)
        empty_files = stats.get('empty_files', 0)
        
        files_metadata = f'''
            <p><strong>📁 Total Files Attempted:</strong> {total_attempted}</p>
            <p><strong>✅ Files with Data:</strong> {files_count}</p>
            <p><strong>📭 Empty Files (0 refs in source):</strong> {empty_files}</p>'''
    
    html_content = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <title>Reference Matching Report{title_suffix}</title>
        <meta charset="utf-8">
        <style>
            body {{ 
                font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
                margin: 0;
                padding: 20px;
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                min-height: 100vh;
            }}
            .container {{ 
                max-width: 1200px;
                margin: 0 auto;
                background: white;
                padding: 40px;
                border-radius: 15px;
                box-shadow: 0 10px 40px rgba(0,0,0,0.2);
            }}
            h1 {{ 
                color: #2c3e50;
                border-bottom: 4px solid #3498db;
                padding-bottom: 15px;
                margin-top: 0;
                font-size: 2.5em;
            }}
            h2 {{ 
                color: #34495e;
                margin-top: 40px;
                margin-bottom: 20px;
                font-size: 1.8em;
                border-left: 5px solid #3498db;
                padding-left: 15px;
            }}
            .metadata {{
                background: #ecf0f1;
                padding: 15px;
                border-radius: 8px;
                margin-bottom: 30px;
            }}
            .metadata p {{
                margin: 5px 0;
                color: #555;
            }}
            .stats-grid {{
                display: grid;
                grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
                gap: 20px;
                margin: 20px 0;
            }}
            .stat-box {{ 
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                padding: 25px;
                border-radius: 12px;
                text-align: center;
                box-shadow: 0 4px 15px rgba(0,0,0,0.1);
                transition: transform 0.3s ease;
            }}
            .stat-box:hover {{
                transform: translateY(-5px);
                box-shadow: 0 6px 20px rgba(0,0,0,0.15);
            }}
            .stat-value {{ 
                font-size: 42px;
                font-weight: bold;
                color: white;
                margin: 10px 0;
            }}
            .stat-label {{ 
                color: rgba(255,255,255,0.9);
                font-size: 14px;
                text-transform: uppercase;
                letter-spacing: 1px;
            }}
            .success {{ color: #27ae60; }}
            .warning {{ color: #f39c12; }}
            .error {{ color: #e74c3c; }}
            
            table {{ 
                width: 100%;
                border-collapse: collapse;
                margin-top: 20px;
                box-shadow: 0 2px 8px rgba(0,0,0,0.1);
            }}
            th {{ 
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                color: white;
                padding: 15px;
                text-align: left;
                font-weight: 600;
                text-transform: uppercase;
                font-size: 14px;
                letter-spacing: 0.5px;
            }}
            td {{ 
                padding: 12px 15px;
                border-bottom: 1px solid #ecf0f1;
            }}
            tr:hover {{ 
                background: #f8f9fa;
            }}
            tr:last-child td {{
                border-bottom: none;
            }}
            
            .progress-bar {{ 
                width: 100%;
                height: 40px;
                background: #ecf0f1;
                border-radius: 20px;
                overflow: hidden;
                box-shadow: inset 0 2px 4px rgba(0,0,0,0.1);
                position: relative;
            }}
            .progress-fill {{ 
                height: 100%;
                background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
                transition: width 0.5s ease;
                display: flex;
                align-items: center;
                justify-content: center;
                color: white;
                font-weight: bold;
                font-size: 16px;
            }}
            
            .info-card {{
                background: #f8f9fa;
                border-left: 4px solid #3498db;
                padding: 15px;
                margin: 20px 0;
                border-radius: 5px;
            }}
            
            .log-links {{
                background: #ecf0f1;
                padding: 20px;
                border-radius: 10px;
                margin-top: 30px;
            }}
            .log-links ul {{
                list-style: none;
                padding: 0;
                margin: 0;
            }}
            .log-links li {{
                margin: 10px 0;
                padding: 10px;
                background: white;
                border-radius: 5px;
                transition: background 0.3s ease;
            }}
            .log-links li:hover {{
                background: #e3e7eb;
            }}
            .log-links a {{
                color: #3498db;
                text-decoration: none;
                font-weight: 500;
                display: flex;
                align-items: center;
            }}
            .log-links a:hover {{
                color: #2980b9;
            }}
            
            .badge {{
                display: inline-block;
                padding: 5px 12px;
                border-radius: 20px;
                font-size: 12px;
                font-weight: bold;
                margin-left: 10px;
            }}
            .badge-success {{
                background: #27ae60;
                color: white;
            }}
            .badge-warning {{
                background: #f39c12;
                color: white;
            }}
            .badge-info {{
                background: #3498db;
                color: white;
            }}
            
            @media print {{
                body {{
                    background: white;
                }}
                .container {{
                    box-shadow: none;
                }}
            }}
        </style>
    </head>
    <body>
        <div class="container">
            <h1>📊 Reference Matching Report{title_suffix}</h1>
            
            <div class="metadata">
                <p><strong>📅 Generated:</strong> {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
                {files_metadata}
                <p><strong>🎯 Report Type:</strong> {"Aggregate (Multiple Files)" if is_aggregate else "Single File"}</p>
            </div>

            {generate_file_breakdown_box(stats, is_aggregate)}
            <h2>📈 Summary Statistics</h2>
            <div class="stats-grid">
                <div class="stat-box">
                    <div class="stat-label">Total References</div>
                    <div class="stat-value">{total_refs:,}</div>
                </div>
                <div class="stat-box">
                    <div class="stat-label">Matches Found</div>
                    <div class="stat-value">{matches:,}</div>
                </div>
                <div class="stat-box">
                    <div class="stat-label">Match Rate</div>
                    <div class="stat-value">{match_rate:.1f}%</div>
                </div>
                <div class="stat-box">
                    <div class="stat-label">Errors</div>
                    <div class="stat-value">{errors:,}</div>
                </div>
                <div class="stat-box">
                    <div class="stat-label">🔧 Grobid Fallbacks</div>
                    <div class="stat-value">{grobid_fallbacks:,}</div>
                </div>
                <div class="stat-box">
                    <div class="stat-label">✅ Grobid Successes</div>
                    <div class="stat-value">{grobid_successes:,}</div>
                </div>
                <div class="stat-box">
                    <div class="stat-label">Grobid Success Rate</div>
                    <div class="stat-value">{grobid_success_rate:.1f}%</div>
                </div>
            </div>

            <h2>📊 Match Rate Progress</h2>
            <div class="progress-bar">
                <div class="progress-fill" style="width: {match_rate:.1f}%">
                    {match_rate:.1f}% ({matches:,}/{total_refs:,})
                </div>
            </div>
            
            <div class="info-card">
                <strong>ℹ️ Coverage Breakdown</strong>
                <ul style="margin: 10px 0 0 20px;">
                    <li>References with DOI: {refs_with_doi:,} ({doi_coverage:.1f}%)</li>
                    <li>References with Title: {refs_with_title:,} ({title_coverage:.1f}%)</li>
                    <li>References with Author: {refs_with_author:,} ({author_coverage:.1f}%)</li>
                    <li>References with Year: {refs_with_year:,} ({year_coverage:.1f}%)</li>
                    <li>References with Volume: {refs_with_volume:,} ({volume_coverage:.1f}%)</li>
                    <li>References with Page: {refs_with_page:,} ({page_coverage:.1f}%)</li>
                </ul>
            </div>
            
            <h2>🔍 Query Type Breakdown</h2>
            <table>
                <thead>
                    <tr>
                        <th>Query Type</th>
                        <th style="text-align: center;">Count</th>
                        <th style="text-align: center;">Percentage</th>
                        <th style="text-align: center;">Status</th>
                    </tr>
                </thead>
                <tbody>
                    {query_type_rows_html}
                </tbody>
            </table>
            
            <h2>📊 Field-by-Field Match Analysis</h2>
            
            <h3>🔗 DOI Statistics</h3>
            <table>
                <thead>
                    <tr>
                        <th>Metric</th>
                        <th style="text-align: right;">Value</th>
                    </tr>
                </thead>
                <tbody>
                    <tr>
                        <td><strong>References with DOI</strong></td>
                        <td style="text-align: right;">{refs_with_doi:,}</td>
                    </tr>
                    <tr>
                        <td><strong>DOI Matches</strong></td>
                        <td style="text-align: right;" class="success"><strong>{doi_matches:,}</strong></td>
                    </tr>
                    <tr>
                        <td><strong>DOI Match Rate</strong></td>
                        <td style="text-align: right;">
                            <strong>{doi_match_rate:.1f}%</strong>
                            <span class="badge {"badge-success" if doi_match_rate >= 50 else "badge-warning"}">
                                {"Good" if doi_match_rate >= 50 else "Needs Improvement"}
                            </span>
                        </td>
                    </tr>
                    <tr>
                        <td><strong>DOI Contribution to Matches</strong></td>
                        <td style="text-align: right;">
                            {doi_contribution:.1f}% of all matches
                        </td>
                    </tr>
                </tbody>
            </table>
            
            <h3>👤 Author Statistics</h3>
            <table>
                <thead>
                    <tr>
                        <th>Metric</th>
                        <th style="text-align: right;">Value</th>
                    </tr>
                </thead>
                <tbody>
                    <tr>
                        <td><strong>References with Author</strong></td>
                        <td style="text-align: right;">{refs_with_author:,}</td>
                    </tr>
                    <tr>
                        <td><strong>Author Exact Matches</strong></td>
                        <td style="text-align: right;" class="success"><strong>{author_matches:,}</strong></td>
                    </tr>
                    <tr>
                        <td><strong>Author Match Rate</strong></td>
                        <td style="text-align: right;">
                            <strong>{author_match_rate:.1f}%</strong>
                            <span class="badge {"badge-success" if author_match_rate >= 50 else "badge-warning"}">
                                {"Good" if author_match_rate >= 50 else "Needs Improvement"}
                            </span>
                        </td>
                    </tr>
                    <tr>
                        <td><strong>Author Contribution to Matches</strong></td>
                        <td style="text-align: right;">
                            {author_contribution:.1f}% of all matches
                        </td>
                    </tr>
                </tbody>
            </table>
            
            <h3>📰 Title Statistics</h3>
            <table>
                <thead>
                    <tr>
                        <th>Metric</th>
                        <th style="text-align: right;">Value</th>
                    </tr>
                </thead>
                <tbody>
                    <tr>
                        <td><strong>References with Title</strong></td>
                        <td style="text-align: right;">{refs_with_title:,}</td>
                    </tr>
                    <tr>
                        <td><strong>Title Exact Matches</strong></td>
                        <td style="text-align: right;" class="success"><strong>{title_exact:,}</strong></td>
                    </tr>
                    <tr>
                        <td><strong>Title Fuzzy Matches</strong></td>
                        <td style="text-align: right;"><strong>{title_fuzzy:,}</strong></td>
                    </tr>
                    <tr>
                        <td><strong>Title Total Matches</strong></td>
                        <td style="text-align: right;" class="success"><strong>{title_total:,}</strong></td>
                    </tr>
                    <tr>
                        <td><strong>Title Match Rate</strong></td>
                        <td style="text-align: right;">
                            <strong>{title_match_rate:.1f}%</strong>
                            <span class="badge {"badge-success" if title_match_rate >= 50 else "badge-warning"}">
                                {"Good" if title_match_rate >= 50 else "Needs Improvement"}
                            </span>
                        </td>
                    </tr>
                    <tr>
                        <td><strong>Title Contribution to Matches</strong></td>
                        <td style="text-align: right;">
                            {title_contribution:.1f}% of all matches
                        </td>
                    </tr>
                </tbody>
            </table>
            
            <h3>📅 Year Statistics</h3>
            <table>
                <thead>
                    <tr>
                        <th>Metric</th>
                        <th style="text-align: right;">Value</th>
                    </tr>
                </thead>
                <tbody>
                    <tr>
                        <td><strong>References with Year</strong></td>
                        <td style="text-align: right;">{refs_with_year:,}</td>
                    </tr>
                    <tr>
                        <td><strong>Year Exact Matches</strong></td>
                        <td style="text-align: right;" class="success"><strong>{year_exact:,}</strong></td>
                    </tr>
                    <tr>
                        <td><strong>Year Adjacent Matches (±1)</strong></td>
                        <td style="text-align: right;"><strong>{year_adjacent:,}</strong></td>
                    </tr>
                    <tr>
                        <td><strong>Year Total Matches</strong></td>
                        <td style="text-align: right;" class="success"><strong>{year_total:,}</strong></td>
                    </tr>
                    <tr>
                        <td><strong>Year Match Rate</strong></td>
                        <td style="text-align: right;">
                            <strong>{year_match_rate:.1f}%</strong>
                            <span class="badge {"badge-success" if year_match_rate >= 50 else "badge-warning"}">
                                {"Good" if year_match_rate >= 50 else "Needs Improvement"}
                            </span>
                        </td>
                    </tr>
                    <tr>
                        <td><strong>Year Contribution to Matches</strong></td>
                        <td style="text-align: right;">
                            {year_contribution:.1f}% of all matches
                        </td>
                    </tr>
                </tbody>
            </table>
            
            <h3>📚 Volume Statistics</h3>
            <table>
                <thead>
                    <tr>
                        <th>Metric</th>
                        <th style="text-align: right;">Value</th>
                    </tr>
                </thead>
                <tbody>
                    <tr>
                        <td><strong>References with Volume</strong></td>
                        <td style="text-align: right;">{refs_with_volume:,}</td>
                    </tr>
                    <tr>
                        <td><strong>Volume Matches</strong></td>
                        <td style="text-align: right;" class="success"><strong>{volume_matches:,}</strong></td>
                    </tr>
                    <tr>
                        <td><strong>Volume Match Rate</strong></td>
                        <td style="text-align: right;">
                            <strong>{volume_match_rate:.1f}%</strong>
                            <span class="badge {"badge-success" if volume_match_rate >= 50 else "badge-warning"}">
                                {"Good" if volume_match_rate >= 50 else "Needs Improvement"}
                            </span>
                        </td>
                    </tr>
                    <tr>
                        <td><strong>Volume Contribution to Matches</strong></td>
                        <td style="text-align: right;">
                            {volume_contribution:.1f}% of all matches
                        </td>
                    </tr>
                </tbody>
            </table>
            
            <h3>📄 Page Statistics</h3>
            <table>
                <thead>
                    <tr>
                        <th>Metric</th>
                        <th style="text-align: right;">Value</th>
                    </tr>
                </thead>
                <tbody>
                    <tr>
                        <td><strong>References with Page</strong></td>
                        <td style="text-align: right;">{refs_with_page:,}</td>
                    </tr>
                    <tr>
                        <td><strong>Page Matches</strong></td>
                        <td style="text-align: right;" class="success"><strong>{page_matches:,}</strong></td>
                    </tr>
                    <tr>
                        <td><strong>Page Match Rate</strong></td>
                        <td style="text-align: right;">
                            <strong>{page_match_rate:.1f}%</strong>
                            <span class="badge {"badge-success" if page_match_rate >= 50 else "badge-warning"}">
                                {"Good" if page_match_rate >= 50 else "Needs Improvement"}
                            </span>
                        </td>
                    </tr>
                    <tr>
                        <td><strong>Page Contribution to Matches</strong></td>
                        <td style="text-align: right;">
                            {page_contribution:.1f}% of all matches
                        </td>
                    </tr>
                </tbody>
            </table>

            <h3>🔧 Grobid Fallback Statistics</h3>
            <table>
                <thead>
                    <tr>
                        <th>Metric</th>
                        <th style="text-align: right;">Value</th>
                    </tr>
                </thead>
                <tbody>
                    <tr>
                        <td><strong>Grobid Fallback Attempts</strong></td>
                        <td style="text-align: right;">{grobid_fallbacks:,}</td>
                    </tr>
                    <tr>
                        <td><strong>Successful Matches After Grobid</strong></td>
                        <td style="text-align: right;" class="success"><strong>{grobid_successes:,}</strong></td>
                    </tr>
                    <tr>
                        <td><strong>Grobid Success Rate</strong></td>
                        <td style="text-align: right;">
                            <strong>{grobid_success_rate:.1f}%</strong>
                            <span class="badge {"badge-success" if grobid_success_rate >= 50 else "badge-warning"}">
                                {"Good" if grobid_success_rate >= 50 else "Needs Improvement"}
                            </span>
                        </td>
                    </tr>
                    <tr>
                        <td><strong>Grobid Contribution to Total Matches</strong></td>
                        <td style="text-align: right;">
                            {(grobid_successes / matches * 100) if matches > 0 else 0:.1f}% of all matches
                        </td>
                    </tr>
                </tbody>
            </table>

            <h2>📁 Log Files</h2>
            <div class="log-links">
                <ul>
                    <li>
                        <a href="reference_matching_main.log">
                            📄 <strong>Main Log</strong> - All processing logs
                        </a>
                    </li>
                    <li>
                        <a href="reference_matching_authors.log">
                            👤 <strong>Authors Log</strong> - Author extraction and matching details
                        </a>
                    </li>
                    <li>
                        <a href="reference_matching_queries.log">
                            🔍 <strong>Queries Log</strong> - SPARQL query execution logs
                        </a>
                    </li>
                    <li>
                        <a href="reference_matching_scores.log">
                            🎯 <strong>Scores Log</strong> - Match scoring details
                        </a>
                    </li>
                    <li>
                        <a href="reference_matching_errors.log">
                            ⚠️ <strong>Errors Log</strong> - Errors and warnings
                        </a>
                    </li>
                    {aggregate_stats_link}
                </ul>
            </div>
            
            <div class="info-card" style="margin-top: 30px; border-left-color: #9b59b6;">
                <strong>💡 Interpretation Guide</strong>
                <ul style="margin: 10px 0 0 20px;">
                    <li><strong>Match Rate 60-100%:</strong> Excellent coverage - Most references found in OpenCitations</li>
                    <li><strong>Match Rate 40-60%:</strong> Good coverage - Typical for mixed datasets</li>
                    <li><strong>Match Rate 20-40%:</strong> Fair coverage - Many conference papers or older publications</li>
                    <li><strong>Match Rate 0-20%:</strong> Low coverage - Check data quality or database availability</li>
                </ul>
                <strong style="margin-top: 15px; display: block;">📊 Field Contribution Guide</strong>
                <ul style="margin: 10px 0 0 20px;">
                    <li><strong>High contribution (>60%):</strong> This field is critical for matching</li>
                    <li><strong>Medium contribution (30-60%):</strong> This field is important</li>
                    <li><strong>Low contribution (<30%):</strong> This field has limited impact</li>
                </ul>
            </div>
        </div>
    </body>
    </html>
    """
    
    try:
        with open(report_file, 'w', encoding='utf-8') as f:
            f.write(html_content)
        # logging.info(f"📄 HTML report generated: {report_file}")
    except Exception as e:
        logging.error(f"Error generating report: {e}")
def generate_query_type_rows(stats: Dict) -> str:
    """Generate HTML table rows for query type breakdown with enhanced styling"""
    query_types = stats.get('query_types', {})
    if not query_types:
        return '<tr><td colspan="4" style="text-align: center; color: #95a5a6;">No query type data available</td></tr>'
    
    total = sum(query_types.values())
    rows = []
    
    # Define icons and descriptions for query types
    query_info = {
        'doi_title': ('🔗📰', 'DOI + Title'),
        'year_and_doi': ('📅🔗', 'Year + DOI'),
        'author_title': ('👤📰', 'Author + Title'),
        'year_author_page': ('📅👤📄', 'Year + Author + Page'),
        'year_volume_page': ('📅📚📄', 'Year + Volume + Page'),
        'year_author_volume': ('📅👤📚', 'Year + Author + Volume')
    }
    
    for qtype, count in sorted(query_types.items(), key=lambda x: x[1], reverse=True):
        percentage = (count / total * 100) if total > 0 else 0
        icon, description = query_info.get(qtype, ('🔍', qtype))
        
        # Badge color based on count
        if percentage >= 40:
            badge_class = 'badge-success'
            status = 'Primary'
        elif percentage >= 20:
            badge_class = 'badge-info'
            status = 'Secondary'
        else:
            badge_class = 'badge-warning'
            status = 'Minor'
        
        rows.append(f"""
            <tr>
                <td>
                    <span style="font-size: 18px;">{icon}</span>
                    <strong style="margin-left: 10px;">{qtype}</strong>
                    <br>
                    <small style="color: #7f8c8d; margin-left: 30px;">{description}</small>
                </td>
                <td style="text-align: center;"><strong>{count:,}</strong></td>
                <td style="text-align: center;">{percentage:.1f}%</td>
                <td style="text-align: center;">
                    <span class="badge {badge_class}">{status}</span>
                </td>
            </tr>
        """)
    
    return "\n".join(rows)
if __name__ == "__main__":
    asyncio.run(main())    