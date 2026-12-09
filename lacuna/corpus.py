"""Literature clients: arXiv, OpenAlex, Crossref, Semantic Scholar, Wikipedia.

Two jobs:

1. **Harvest** — pull records into the local ledger so the concept graph has
   something to reason over. This is what makes the engine work offline and
   makes time-sliced backtesting possible.
2. **Probe** — ask "has anyone written this down?" during novelty screening.

Politeness is not decoration here. arXiv asks for one request per three
seconds and enforces it; OpenAlex and Crossref run a "polite pool" keyed on a
contact address that is the difference between generous limits and being
throttled; Semantic Scholar 429s within a handful of unauthenticated calls.
Every client below routes through the shared rate limiter and the on-disk
cache, so a re-run of the same query costs nothing and annoys nobody.
"""

from __future__ import annotations

import re
import time
import xml.etree.ElementTree as ET
from typing import Iterable, Sequence

from .types import Doc
from .util import (
    HttpCache, HttpError, clean_text, get_logger, http_get, http_json,
    norm_ws, sha, truncate,
)

log = get_logger("lacuna.corpus")

ATOM = "{http://www.w3.org/2005/Atom}"
ARXIV_NS = "{http://arxiv.org/schemas/atom}"


class Source:
    """Common interface. `search` is best-effort: it logs and returns [] on failure,
    because one flaky API must never abort an iteration."""

    name = "base"

    def __init__(self, cfg, cache: HttpCache):
        self.cfg = cfg
        self.cache = cache
        self.mailto = cfg.identity.mailto or ""
        self.ua = cfg.identity.user_agent
        if self.mailto:
            self.ua = f"{self.ua} mailto:{self.mailto}"

    @property
    def min_interval(self) -> float:
        return float(getattr(self.cfg.corpus, f"{self.name}_min_interval_s", 1.0))

    COOLDOWN_S = 600.0

    def search(self, query: str, limit: int = 20, year_max: int | None = None,
               year_min: int | None = None) -> list[Doc]:
        # Circuit breaker: once a source is rate-limiting or unreachable, every
        # further call in the next few minutes only burns retry/backoff time
        # (minutes per idea against Semantic Scholar's unauthenticated tier).
        if time.monotonic() < getattr(self, "_cooldown_until", 0.0):
            return []
        try:
            return self._search(query, limit, year_max, year_min)
        except HttpError as exc:
            if exc.status in (0, 403, 429) or exc.status >= 500:
                self._cooldown_until = time.monotonic() + self.COOLDOWN_S
                log.warning("%s unavailable (HTTP %s); pausing it for %.0fs",
                            self.name, exc.status or "error", self.COOLDOWN_S)
            else:
                log.warning("%s search failed: %s", self.name, truncate(str(exc), 200))
        except Exception as exc:  # malformed payloads are common in the wild
            log.warning("%s search error: %s: %s", self.name, type(exc).__name__,
                        truncate(str(exc), 200))
        return []

    def _search(self, query: str, limit: int, year_max: int | None,
                year_min: int | None) -> list[Doc]:
        raise NotImplementedError


# ------------------------------------------------------------------- OpenAlex


def _deinvert(index: dict | None) -> str:
    """OpenAlex ships abstracts as {word: [positions]} for copyright reasons.
    Reassembling is lossy on punctuation but keeps the terminology, which is
    all the concept graph needs."""
    if not index:
        return ""
    slots: list[tuple[int, str]] = []
    for word, positions in index.items():
        for p in positions or []:
            slots.append((int(p), word))
    if not slots:
        return ""
    slots.sort()
    return " ".join(w for _, w in slots)


class OpenAlex(Source):
    """The broadest single source: ~250M works, all disciplines, free, with
    concept tags already attached."""

    name = "openalex"
    BASE = "https://api.openalex.org/works"
    FIELDS = ("id,doi,title,publication_year,publication_date,abstract_inverted_index,"
              "cited_by_count,primary_location,authorships,topics,type")

    def _search(self, query: str, limit: int, year_max: int | None,
                year_min: int | None) -> list[Doc]:
        filters = []
        if year_min or year_max:
            filters.append(f"publication_year:{year_min or 1800}-{year_max or 2100}")
        filters.append("has_abstract:true")
        params = {
            "search": query,
            "per-page": min(200, max(1, limit)),
            "select": self.FIELDS,
            "filter": ",".join(filters) or None,
            "mailto": self.mailto or None,
        }
        data = http_json(self.BASE, params=params, cache=self.cache,
                         rate_key="openalex", min_interval=self.min_interval,
                         user_agent=self.ua)
        return [self._to_doc(w) for w in (data.get("results") or [])][:limit]

    def _to_doc(self, w: dict) -> Doc:
        oid = (w.get("id") or "").rsplit("/", 1)[-1]
        loc = w.get("primary_location") or {}
        src = (loc.get("source") or {}) if isinstance(loc, dict) else {}
        return Doc(
            id=f"openalex:{oid}",
            source="openalex",
            native_id=oid,
            title=norm_ws(w.get("title") or ""),
            abstract=clean_text(_deinvert(w.get("abstract_inverted_index")),
                                self.cfg.corpus.max_abstract_chars),
            year=int(w.get("publication_year") or 0),
            published=w.get("publication_date") or "",
            authors=[(a.get("author") or {}).get("display_name", "")
                     for a in (w.get("authorships") or [])][:20],
            venue=(src.get("display_name") or "") if isinstance(src, dict) else "",
            doi=(w.get("doi") or "").replace("https://doi.org/", ""),
            url=w.get("id") or "",
            concepts=[{"name": (t.get("display_name") or "").lower(),
                       "score": float(t.get("score") or 0)}
                      for t in (w.get("topics") or [])][:8],
            citations=int(w.get("cited_by_count") or 0),
        )

    def sample_recent(self, topic_filter: str, limit: int = 200,
                      year_min: int = 0, year_max: int | None = None,
                      cursor: str = "*") -> tuple[list[Doc], str]:
        """Cursor-paged bulk harvest for building the concept graph.

        `topic_filter` is a raw OpenAlex filter fragment, e.g.
        `topics.id:T10017` or `default.search:protein folding`.
        """
        filters = [topic_filter, "has_abstract:true"]
        if year_min or year_max:
            filters.append(f"publication_year:{year_min or 1800}-{year_max or 2100}")
        params = {
            "filter": ",".join(f for f in filters if f),
            "per-page": min(200, limit),
            "cursor": cursor,
            "select": self.FIELDS,
            "mailto": self.mailto or None,
        }
        data = http_json(self.BASE, params=params, cache=self.cache,
                         rate_key="openalex", min_interval=self.min_interval,
                         user_agent=self.ua)
        docs = [self._to_doc(w) for w in (data.get("results") or [])]
        nxt = ((data.get("meta") or {}).get("next_cursor")) or ""
        return docs, nxt


# ---------------------------------------------------------------------- arXiv


class ArxivSource(Source):
    """Preprints, and the fastest-moving surface in physics/CS/math/bio.

    Note the hard courtesy limit: one request per three seconds. The client
    enforces it globally, so parallel callers still behave.
    """

    name = "arxiv"
    BASE = "https://export.arxiv.org/api/query"

    def _search(self, query: str, limit: int, year_max: int | None,
                year_min: int | None) -> list[Doc]:
        params = {
            "search_query": _arxiv_query(query),
            "start": 0,
            "max_results": min(100, max(1, limit)),
            "sortBy": "relevance",
            "sortOrder": "descending",
        }
        raw = http_get(self.BASE, params=params, cache=self.cache,
                       rate_key="arxiv", min_interval=self.min_interval,
                       accept="application/atom+xml", user_agent=self.ua)
        docs = self._parse(raw)
        if year_max:
            docs = [d for d in docs if d.year and d.year <= year_max]
        if year_min:
            docs = [d for d in docs if d.year and d.year >= year_min]
        return docs[:limit]

    def listing(self, category: str, limit: int = 200, start: int = 0) -> list[Doc]:
        """Most recent submissions in a category — the engine's fresh-idea intake."""
        params = {
            "search_query": f"cat:{category}",
            "start": start,
            "max_results": min(200, limit),
            "sortBy": "submittedDate",
            "sortOrder": "descending",
        }
        raw = http_get(self.BASE, params=params, cache=self.cache,
                       rate_key="arxiv", min_interval=self.min_interval,
                       accept="application/atom+xml", user_agent=self.ua,
                       use_cache=False)  # freshness is the whole point
        return self._parse(raw)

    def _parse(self, raw: bytes) -> list[Doc]:
        root = ET.fromstring(raw)
        out: list[Doc] = []
        for entry in root.findall(f"{ATOM}entry"):
            aid = (entry.findtext(f"{ATOM}id") or "").rsplit("/", 1)[-1]
            if not aid:
                continue
            published = entry.findtext(f"{ATOM}published") or ""
            year = int(published[:4]) if published[:4].isdigit() else 0
            cats = [c.get("term", "") for c in entry.findall(f"{ATOM}category")]
            doi = entry.findtext(f"{ARXIV_NS}doi") or ""
            out.append(Doc(
                id=f"arxiv:{aid}",
                source="arxiv",
                native_id=aid,
                title=norm_ws(entry.findtext(f"{ATOM}title") or ""),
                abstract=clean_text(entry.findtext(f"{ATOM}summary") or "",
                                    self.cfg.corpus.max_abstract_chars),
                year=year,
                published=published[:10],
                authors=[norm_ws(a.findtext(f"{ATOM}name") or "")
                         for a in entry.findall(f"{ATOM}author")][:20],
                venue="arXiv",
                doi=doi,
                url=f"https://arxiv.org/abs/{aid}",
                concepts=[{"name": c.lower(), "score": 1.0} for c in cats[:6]],
            ))
        return out


_ARXIV_BAD = re.compile(r'[^\w\s"\-]')


def _arxiv_query(query: str) -> str:
    """arXiv's query grammar is unforgiving; anything exotic yields zero hits
    rather than an error, which is the worst failure mode for a novelty probe."""
    q = _ARXIV_BAD.sub(" ", query).strip()
    words = [w for w in q.split() if len(w) > 2][:12]
    if not words:
        return "all:science"
    return " AND ".join(f'all:"{w}"' if " " in w else f"all:{w}" for w in words[:6])


# ------------------------------------------------------------------- Crossref


class Crossref(Source):
    """Publisher metadata for ~150M DOIs. Abstracts are patchy but the
    bibliographic coverage of formally published work is unmatched."""

    name = "crossref"
    BASE = "https://api.crossref.org/works"

    def _search(self, query: str, limit: int, year_max: int | None,
                year_min: int | None) -> list[Doc]:
        params = {
            "query.bibliographic": query,
            "rows": min(100, max(1, limit)),
            "select": "DOI,title,abstract,issued,author,container-title,"
                      "is-referenced-by-count,URL,type",
            "mailto": self.mailto or None,
        }
        if year_min or year_max:
            params["filter"] = ",".join(filter(None, [
                f"from-pub-date:{year_min}-01-01" if year_min else "",
                f"until-pub-date:{year_max}-12-31" if year_max else "",
            ])) or None
        data = http_json(self.BASE, params=params, cache=self.cache,
                         rate_key="crossref", min_interval=self.min_interval,
                         user_agent=self.ua)
        items = ((data.get("message") or {}).get("items")) or []
        return [self._to_doc(it) for it in items][:limit]

    def _to_doc(self, it: dict) -> Doc:
        doi = it.get("DOI") or ""
        parts = ((it.get("issued") or {}).get("date-parts") or [[0]])[0]
        year = int(parts[0]) if parts and parts[0] else 0
        title = " ".join(it.get("title") or []) or ""
        return Doc(
            id=f"doi:{doi}" if doi else f"crossref:{sha(title, year)}",
            source="crossref",
            native_id=doi,
            title=norm_ws(title),
            abstract=clean_text(it.get("abstract") or "",
                                self.cfg.corpus.max_abstract_chars),
            year=year,
            authors=[norm_ws(f"{a.get('given','')} {a.get('family','')}")
                     for a in (it.get("author") or [])][:20],
            venue=" ".join(it.get("container-title") or []),
            doi=doi,
            url=it.get("URL") or (f"https://doi.org/{doi}" if doi else ""),
            citations=int(it.get("is-referenced-by-count") or 0),
        )


# ----------------------------------------------------------- Semantic Scholar


class SemanticScholar(Source):
    """Good citation graph and TLDRs, but the unauthenticated tier 429s fast —
    treated as a bonus source, never a required one."""

    name = "s2"
    BASE = "https://api.semanticscholar.org/graph/v1/paper/search"

    def _search(self, query: str, limit: int, year_max: int | None,
                year_min: int | None) -> list[Doc]:
        params = {
            "query": query,
            "limit": min(100, max(1, limit)),
            "fields": "paperId,title,abstract,year,authors,venue,externalIds,"
                      "citationCount,url",
        }
        if year_min or year_max:
            params["year"] = f"{year_min or 1800}-{year_max or 2100}"
        data = http_json(self.BASE, params=params, cache=self.cache,
                         rate_key="s2", min_interval=self.min_interval,
                         user_agent=self.ua, retries=1)
        return [self._to_doc(p) for p in (data.get("data") or [])][:limit]

    def _to_doc(self, p: dict) -> Doc:
        ext = p.get("externalIds") or {}
        return Doc(
            id=f"s2:{p.get('paperId')}",
            source="s2",
            native_id=p.get("paperId") or "",
            title=norm_ws(p.get("title") or ""),
            abstract=clean_text(p.get("abstract") or "",
                                self.cfg.corpus.max_abstract_chars),
            year=int(p.get("year") or 0),
            authors=[a.get("name", "") for a in (p.get("authors") or [])][:20],
            venue=p.get("venue") or "",
            doi=ext.get("DOI", "") or "",
            url=p.get("url") or "",
            citations=int(p.get("citationCount") or 0),
        )


# ------------------------------------------------------------------ Wikipedia


class Wikipedia(Source):
    """The textbook-knowledge check. If an "idea" has a Wikipedia article, it is
    not novel — this is the cheapest way to catch the most embarrassing class
    of false positive."""

    name = "wikipedia"
    SEARCH = "https://en.wikipedia.org/w/api.php"

    def _search(self, query: str, limit: int, year_max: int | None,
                year_min: int | None) -> list[Doc]:
        params = {
            "action": "query", "list": "search", "srsearch": query,
            "srlimit": min(50, max(1, limit)), "format": "json",
            "srprop": "snippet|timestamp",
        }
        data = http_json(self.SEARCH, params=params, cache=self.cache,
                         rate_key="wikipedia", min_interval=self.min_interval,
                         user_agent=self.ua)
        hits = ((data.get("query") or {}).get("search")) or []
        out = []
        for h in hits[:limit]:
            title = h.get("title") or ""
            snippet = re.sub(r"<[^>]+>", "", h.get("snippet") or "")
            out.append(Doc(
                id=f"wikipedia:{title.replace(' ', '_')}",
                source="wikipedia",
                native_id=title,
                title=title,
                abstract=clean_text(snippet, 1000),
                year=int((h.get("timestamp") or "0")[:4] or 0),
                venue="Wikipedia",
                url=f"https://en.wikipedia.org/wiki/{title.replace(' ', '_')}",
            ))
        return out


SOURCES = {
    "openalex": OpenAlex,
    "arxiv": ArxivSource,
    "crossref": Crossref,
    "s2": SemanticScholar,
    "wikipedia": Wikipedia,
}


class Corpus:
    """Facade over the sources plus the local store."""

    def __init__(self, cfg, store):
        self.cfg = cfg
        self.store = store
        self.cache = HttpCache(cfg.paths.cache_db, cfg.corpus.cache_ttl_days)
        self.sources: dict[str, Source] = {}
        for name in cfg.corpus.sources:
            cls = SOURCES.get(name)
            if cls is None:
                log.warning("unknown corpus source %r", name)
                continue
            self.sources[name] = cls(cfg, self.cache)
        # s2 is available on request even when not in the default rotation.
        if "s2" not in self.sources:
            self.sources["s2"] = SemanticScholar(cfg, self.cache)

    def search(self, query: str, sources: Sequence[str] | None = None,
               limit: int = 20, year_max: int | None = None,
               year_min: int | None = None) -> dict[str, list[Doc]]:
        out: dict[str, list[Doc]] = {}
        for name in (sources or self.cfg.corpus.sources):
            src = self.sources.get(name)
            if src is None:
                continue
            out[name] = src.search(query, limit=limit, year_max=year_max,
                                   year_min=year_min)
        return out

    def harvest(self, queries: Iterable[str], sources: Sequence[str] | None = None,
                per_query: int = 100, year_min: int | None = None,
                year_max: int | None = None) -> dict:
        """Pull records into the ledger. Returns counts per source."""
        stats: dict[str, int] = {}
        seen = 0
        for q in queries:
            results = self.search(q, sources=sources, limit=per_query,
                                  year_min=year_min, year_max=year_max)
            for name, docs in results.items():
                docs = [d for d in docs if d.title and (d.abstract or d.source == "wikipedia")]
                if not docs:
                    continue
                added = self.store.upsert_docs(docs)
                stats[name] = stats.get(name, 0) + added
                seen += len(docs)
        stats["_seen"] = seen
        return stats

    def cache_stats(self) -> dict:
        return self.cache.stats()
