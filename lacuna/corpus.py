"""Literature clients: arXiv, OpenAlex, Crossref, Semantic Scholar, Wikipedia,
PubMed, Europe PMC and ClinicalTrials.gov.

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
        self.last_error = ""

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
            self.last_error = "cooldown"
            return []
        self.last_error = ""
        try:
            return self._search(query, limit, year_max, year_min)
        except HttpError as exc:
            self.last_error = f"HTTP {exc.status}" if exc.status else truncate(str(exc), 120)
            if exc.status in (0, 403, 429) or exc.status >= 500:
                self._cooldown_until = time.monotonic() + self.COOLDOWN_S
                log.warning("%s unavailable (HTTP %s); pausing it for %.0fs",
                            self.name, exc.status or "error", self.COOLDOWN_S)
            else:
                log.warning("%s search failed: %s", self.name, truncate(str(exc), 200))
        except Exception as exc:  # malformed payloads are common in the wild
            self.last_error = f"{type(exc).__name__}: {truncate(str(exc), 120)}"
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


# --------------------------------------------------------------------- PubMed


_LUCENE_BAD = re.compile(r'[^\w\s"\-]')


def _year_of(text: str) -> int:
    m = re.search(r"(1[89]\d\d|20\d\d)", text or "")
    return int(m.group(1)) if m else 0


def _dedupe_concepts(pairs) -> list[dict]:
    out: dict[str, dict] = {}
    for name, score in pairs:
        key = (name or "").lower().strip()
        if key and key not in out:  # first (highest-priority) mention wins
            out[key] = {"name": key, "score": score}
    return list(out.values())


def _pmid_id(pmid: str) -> str:
    # PubMed and Europe PMC both index MEDLINE; a shared id scheme means the
    # same paper harvested through either source lands on one ledger row
    # instead of being double-counted in the co-occurrence graph.
    return f"pmid:{pmid}"


class PubMed(Source):
    """MEDLINE via NCBI E-utilities: the corpus Swanson's own discoveries were
    made on, ~37M biomedical records with curated MeSH indexing.

    MeSH descriptors are kept as `concepts` — controlled vocabulary written by
    human indexers — rather than merged into the abstract, so the n-gram graph
    still sees only author language. NCBI allows 3 requests/s anonymously and
    10/s with a free API key (`corpus.ncbi_api_key`, user config only).
    """

    name = "pubmed"
    ESEARCH = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
    EFETCH = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"

    def __init__(self, cfg, cache: HttpCache):
        super().__init__(cfg, cache)
        import os
        self.api_key = (getattr(cfg.corpus, "ncbi_api_key", "") or
                        os.environ.get("NCBI_API_KEY", ""))

    @property
    def min_interval(self) -> float:
        base = super().min_interval
        return min(base, 0.11) if self.api_key else base

    def _common(self) -> dict:
        return {"tool": "lacuna", "email": self.mailto or None,
                "api_key": self.api_key or None}

    def _search(self, query: str, limit: int, year_max: int | None,
                year_min: int | None) -> list[Doc]:
        params = {"db": "pubmed", "term": f"({query}) AND hasabstract",
                  "retmax": min(200, max(1, limit)), "retmode": "json",
                  "sort": "relevance", **self._common()}
        if year_min or year_max:  # E-utilities needs both ends of the range
            params.update(datetype="pdat", mindate=str(year_min or 1800),
                          maxdate=str(year_max or 2100))
        data = http_json(self.ESEARCH, params=params, cache=self.cache,
                         rate_key="ncbi", min_interval=self.min_interval,
                         user_agent=self.ua)
        ids = ((data.get("esearchresult") or {}).get("idlist")) or []
        return self.fetch(ids[:limit])

    def fetch(self, pmids: Sequence[str]) -> list[Doc]:
        if not pmids:
            return []
        raw = http_get(self.EFETCH, params={"db": "pubmed", "id": ",".join(pmids),
                                            "retmode": "xml", **self._common()},
                       cache=self.cache, rate_key="ncbi",
                       min_interval=self.min_interval, accept="application/xml",
                       user_agent=self.ua)
        docs = {d.native_id: d for d in self._parse(raw)}
        return [docs[p] for p in pmids if p in docs]  # keep relevance order

    def _parse(self, raw: bytes) -> list[Doc]:
        root = ET.fromstring(raw)
        out: list[Doc] = []
        for art in root.iter("PubmedArticle"):
            cit = art.find("MedlineCitation")
            if cit is None:
                continue
            pmid = (cit.findtext("PMID") or "").strip()
            a = cit.find("Article")
            if not pmid or a is None:
                continue
            # AbstractText carries inline markup (<i>, <sup>) and, for
            # structured abstracts, one element per labelled section.
            # Older records (e.g. POPLINE/PIP) keep the only English abstract
            # in OtherAbstract; `hasabstract` matches them, so read it too.
            texts = a.findall("Abstract/AbstractText") or [
                t for oa in cit.findall("OtherAbstract")
                if (oa.get("Language") or "eng") == "eng"
                for t in oa.findall("AbstractText")]
            parts = []
            for t in texts:
                body = norm_ws("".join(t.itertext()))
                label = t.get("Label")
                parts.append(f"{label.title()}: {body}" if label and body else body)
            pub = a.find("Journal/JournalIssue/PubDate")
            year = 0
            if pub is not None:
                year = _year_of(pub.findtext("Year") or pub.findtext("MedlineDate") or "")
            authors = []
            for au in a.findall("AuthorList/Author"):
                nm = au.findtext("CollectiveName") or \
                    f"{au.findtext('ForeName') or ''} {au.findtext('LastName') or ''}"
                if norm_ws(nm):
                    authors.append(norm_ws(nm))
            doi = ""
            for aid in art.findall("PubmedData/ArticleIdList/ArticleId"):
                if aid.get("IdType") == "doi":
                    doi = (aid.text or "").strip()
            mesh = [{"name": (m.findtext("DescriptorName") or "").lower(),
                     "score": 1.0 if (m.find("DescriptorName") is not None and
                                      m.find("DescriptorName").get("MajorTopicYN") == "Y")
                     else 0.5}
                    for m in cit.findall("MeshHeadingList/MeshHeading")]
            out.append(Doc(
                id=_pmid_id(pmid),
                source="pubmed",
                native_id=pmid,
                title=norm_ws("".join(a.find("ArticleTitle").itertext())
                              if a.find("ArticleTitle") is not None else ""),
                abstract=clean_text(" ".join(p for p in parts if p),
                                    self.cfg.corpus.max_abstract_chars),
                year=year,
                authors=authors[:20],
                venue=norm_ws(a.findtext("Journal/Title") or ""),
                doi=doi,
                url=f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
                concepts=[m for m in mesh if m["name"]][:12],
            ))
        return out


# ----------------------------------------------------------------- Europe PMC


class EuropePMC(Source):
    """PubMed plus PMC full-text records, Agricola, patents and — the reason to
    run it alongside PubMed — bioRxiv/medRxiv/Research Square preprints, which
    is where a "new" biomedical connection usually appears first. Abstracts
    come back inline in one call, no second fetch."""

    name = "europepmc"
    BASE = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"

    def _search(self, query: str, limit: int, year_max: int | None,
                year_min: int | None) -> list[Doc]:
        q = norm_ws(_LUCENE_BAD.sub(" ", query)) or "science"
        q = f"({q}) AND HAS_ABSTRACT:y"
        if year_min or year_max:
            q += f" AND PUB_YEAR:[{year_min or 1800} TO {year_max or 2100}]"
        params = {"query": q, "format": "json", "resultType": "core",
                  "pageSize": min(100, max(1, limit)), "cursorMark": "*"}
        data = http_json(self.BASE, params=params, cache=self.cache,
                         rate_key="europepmc", min_interval=self.min_interval,
                         user_agent=self.ua)
        items = ((data.get("resultList") or {}).get("result")) or []
        return [self._to_doc(r) for r in items][:limit]

    def _to_doc(self, r: dict) -> Doc:
        src, rid = r.get("source") or "", r.get("id") or ""
        pmid, doi = r.get("pmid") or "", r.get("doi") or ""
        if pmid:
            did = _pmid_id(pmid)
        elif doi:
            did = f"doi:{doi}"
        else:
            did = f"europepmc:{src}:{rid}"
        authors = [a.get("fullName", "") for a in
                   ((r.get("authorList") or {}).get("author") or [])]
        if not authors and r.get("authorString"):
            authors = [s.strip() for s in r["authorString"].split(",")]
        journal = ((r.get("journalInfo") or {}).get("journal") or {}).get("title") or ""
        venue = journal or ("preprint" if src == "PPR" else src)
        mesh = [{"name": (m.get("descriptorName") or "").lower(),
                 "score": 1.0 if m.get("majorTopic_YN") == "Y" else 0.5}
                for m in ((r.get("meshHeadingList") or {}).get("meshHeading") or [])]
        kws = [{"name": k.lower(), "score": 0.5}
               for k in ((r.get("keywordList") or {}).get("keyword") or [])]
        return Doc(
            id=did,
            source="europepmc",
            native_id=f"{src}:{rid}",
            title=norm_ws(re.sub(r"<[^>]+>", "", r.get("title") or "")),
            abstract=clean_text(r.get("abstractText") or "",
                                self.cfg.corpus.max_abstract_chars),
            year=int(r.get("pubYear") or 0),
            published=r.get("firstPublicationDate") or "",
            authors=[a for a in authors if a][:20],
            venue=venue,
            doi=doi,
            url=f"https://europepmc.org/article/{src}/{rid}",
            concepts=[c for c in (mesh or kws) if c["name"]][:12],
            citations=int(r.get("citedByCount") or 0),
        )


# ----------------------------------------------------------- ClinicalTrials.gov


class ClinicalTrials(Source):
    """Registered human studies (ClinicalTrials.gov API v2).

    The novelty screen's most specific false-positive catcher for biomedical
    bridges: "drug A might help condition C" is not new if someone has already
    registered a trial of A in C — often years before any paper says so. The
    record's text is built from conditions, interventions and the brief
    summary, so A and C co-occur in it exactly as they would in an abstract.
    Year filtering uses the study start date.
    """

    name = "clinicaltrials"
    BASE = "https://clinicaltrials.gov/api/v2/studies"
    FIELDS = ("NCTId,BriefTitle,OfficialTitle,BriefSummary,Condition,Keyword,"
              "InterventionName,StartDate,OverallStatus,LeadSponsorName,Phase")

    def _search(self, query: str, limit: int, year_max: int | None,
                year_min: int | None) -> list[Doc]:
        params = {"query.term": query, "pageSize": min(100, max(1, limit)),
                  "format": "json", "fields": self.FIELDS}
        if year_min or year_max:
            params["filter.advanced"] = (f"AREA[StartDate]RANGE[{year_min or 1900}-01-01,"
                                         f"{year_max or 2100}-12-31]")
        data = http_json(self.BASE, params=params, cache=self.cache,
                         rate_key="clinicaltrials", min_interval=self.min_interval,
                         user_agent=self.ua)
        docs = [self._to_doc(s) for s in (data.get("studies") or [])]
        # Belt and braces for backtests: a study with no start date must not
        # leak into a frozen past.
        if year_max:
            docs = [d for d in docs if d.year and d.year <= year_max]
        if year_min:
            docs = [d for d in docs if d.year and d.year >= year_min]
        return docs[:limit]

    def _to_doc(self, s: dict) -> Doc:
        p = s.get("protocolSection") or {}
        ident = p.get("identificationModule") or {}
        nct = ident.get("nctId") or ""
        conds = (p.get("conditionsModule") or {}).get("conditions") or []
        kws = (p.get("conditionsModule") or {}).get("keywords") or []
        ivs = [i.get("name", "") for i in
               ((p.get("armsInterventionsModule") or {}).get("interventions") or [])]
        status = p.get("statusModule") or {}
        start = ((status.get("startDateStruct") or {}).get("date")) or ""
        summary = (p.get("descriptionModule") or {}).get("briefSummary") or ""
        phases = (p.get("designModule") or {}).get("phases") or []
        text = " ".join(filter(None, [
            f"Conditions: {'; '.join(conds)}." if conds else "",
            f"Interventions: {'; '.join(i for i in ivs if i)}." if any(ivs) else "",
            summary,
        ]))
        sponsor = ((p.get("sponsorCollaboratorsModule") or {}).get("leadSponsor")
                   or {}).get("name") or ""
        return Doc(
            id=f"nct:{nct}",
            source="clinicaltrials",
            native_id=nct,
            title=norm_ws(ident.get("officialTitle") or ident.get("briefTitle") or ""),
            abstract=clean_text(text, self.cfg.corpus.max_abstract_chars),
            year=_year_of(start[:4]),
            published=start,
            authors=[sponsor] if sponsor else [],
            venue="ClinicalTrials.gov" + (f" ({', '.join(phases)})" if phases else ""),
            url=f"https://clinicaltrials.gov/study/{nct}",
            concepts=_dedupe_concepts([(c, 1.0) for c in conds[:8]] +
                                      [(k, 0.5) for k in kws[:4]]),
            raw={"status": status.get("overallStatus") or ""},
        )


SOURCES = {
    "openalex": OpenAlex,
    "arxiv": ArxivSource,
    "crossref": Crossref,
    "s2": SemanticScholar,
    "wikipedia": Wikipedia,
    "pubmed": PubMed,
    "europepmc": EuropePMC,
    "clinicaltrials": ClinicalTrials,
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
                cls = SOURCES.get(name)
                if cls is None:
                    log.warning("unknown corpus source %r", name)
                    continue
                src = cls(self.cfg, self.cache)
                self.sources[name] = src
            out[name] = src.search(query, limit=limit, year_max=year_max,
                                   year_min=year_min)
        return out

    def last_error(self, source_name: str) -> str:
        src = self.sources.get(source_name)
        return src.last_error if src is not None else ""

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

    def close(self) -> None:
        self.cache.close()

    def __enter__(self) -> "Corpus":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
