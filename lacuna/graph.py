"""The concept graph: vocabulary extraction, co-occurrence, and Swanson-ABC
bridging over the harvested corpus.

This is the load-bearing LLM-free layer. Everything here works from `doc`,
`term`, `cooc` and `cooc_year` alone, which is what lets Lacuna produce real
candidate connections with zero model access.

Method:
  * Term extraction: frequency-weighted n-grams per document, stopworded and
    df-bounded (`min_df` / `max_df_frac`) so the vocabulary is neither noise
    nor boilerplate.
  * Co-occurrence: two terms co-occur if they appear in the same document.
    `cooc` holds all-time totals; `cooc_year` holds per-year counts so any
    question can be asked "as of year Y" without leaking later data — the
    property the retrospective backtest depends on.
  * Bridging (Swanson ABC): A-B and B-C are well documented, A-C is not.
    Legs are ranked by normalized PMI rather than raw counts. Raw counts
    reward hub vocabulary ("network", "clinical", "days") that co-occurs with
    everything and bridges nothing; NPMI rewards associations that are
    stronger than chance, which is what a meaningful intermediate concept
    looks like.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field
from typing import Sequence

from .store import Store, _row_to_doc
from .types import Doc
from .util import get_logger, ngrams, tokens

log = get_logger("lacuna.graph")


# ------------------------------------------------------------------- indexing


def index_doc(store: Store, doc: Doc, cfg) -> int:
    """Extract weighted terms for one document and record its co-occurrences.

    Everything happens in one transaction with batched writes: a 40-term
    abstract produces 780 pair upserts, and issuing those as autocommit
    statements was the dominant cost of harvesting.
    """
    words = tokens(doc.text(), min_chars=cfg.terms.min_term_chars)
    if not words:
        return 0
    counts = Counter(ngrams(words[:400], cfg.terms.ngram_max))
    top = counts.most_common(cfg.terms.max_terms_per_doc)
    year = doc.year or 0
    with store.tx() as c:
        rows = []
        for term, n in top:
            weight = n * (1.0 + 0.15 * term.count(" "))
            rows.append((store.term_id(term, year=year), weight))
        c.executemany(
            "INSERT INTO doc_term(doc_id,term_id,weight) VALUES(?,?,?) "
            "ON CONFLICT(doc_id,term_id) DO UPDATE SET weight=excluded.weight",
            [(doc.id, tid, w) for tid, w in rows],
        )
        tids = sorted({tid for tid, _ in rows})
        pairs = [(tids[i], tids[j]) for i in range(len(tids))
                 for j in range(i + 1, len(tids))]
        c.executemany(
            "INSERT INTO cooc(a,b,n,first_year,last_year) VALUES(?,?,1,?,?) "
            "ON CONFLICT(a,b) DO UPDATE SET n=cooc.n+1, "
            "first_year=CASE WHEN excluded.first_year>0 AND "
            "(cooc.first_year=0 OR excluded.first_year<cooc.first_year) "
            "THEN excluded.first_year ELSE cooc.first_year END, "
            "last_year=MAX(cooc.last_year, excluded.last_year)",
            [(a, b, year, year) for a, b in pairs],
        )
        if year:
            c.executemany(
                "INSERT INTO cooc_year(a,b,year,n) VALUES(?,?,?,1) "
                "ON CONFLICT(a,b,year) DO UPDATE SET n=cooc_year.n+1",
                [(a, b, year) for a, b in pairs],
            )
    return len(rows)


def index_new_docs(store: Store, cfg, batch: int = 500) -> int:
    """Index every harvested doc not yet through term extraction. Resumable:
    `doc_term` presence is the marker, so an interrupted run picks up exactly
    where it stopped."""
    total = 0
    while True:
        rows = store.conn.execute(
            "SELECT d.* FROM doc d WHERE NOT EXISTS "
            "(SELECT 1 FROM doc_term t WHERE t.doc_id=d.id) LIMIT ?",
            (batch,),
        ).fetchall()
        if not rows:
            break
        progressed = 0
        for r in rows:
            if index_doc(store, _row_to_doc(r), cfg):
                progressed += 1
        total += progressed
        if progressed == 0 or len(rows) < batch:
            break  # docs with no extractable terms would otherwise loop forever
    if total:
        rebuild_df(store, cfg)
    return total


def rebuild_df(store: Store, cfg) -> int:
    """Recompute document frequency and prune the useless tails: hapax terms
    (`df < min_df`, almost always noise) and near-universal terms
    (`df / N > max_df_frac`, boilerplate the stopword list missed)."""
    c = store.conn
    c.execute(
        "UPDATE term SET df = COALESCE((SELECT COUNT(*) FROM doc_term dt "
        "WHERE dt.term_id = term.id), 0)"
    )
    n_docs = max(1, store.doc_count())
    max_df = max(int(cfg.terms.max_df_frac * n_docs), 5)
    dead = [r[0] for r in c.execute(
        "SELECT id FROM term WHERE df>0 AND (df<? OR df>?)", (cfg.terms.min_df, max_df),
    )]
    if not dead:
        return 0
    with store.tx() as tx:
        tx.execute("CREATE TEMP TABLE IF NOT EXISTS dead_terms(id INTEGER PRIMARY KEY)")
        tx.execute("DELETE FROM dead_terms")
        tx.executemany("INSERT INTO dead_terms(id) VALUES(?)", [(d,) for d in dead])
        tx.execute("DELETE FROM doc_term WHERE term_id IN (SELECT id FROM dead_terms)")
        for table in ("cooc", "cooc_year"):
            tx.execute(f"DELETE FROM {table} WHERE a IN (SELECT id FROM dead_terms) "
                       f"OR b IN (SELECT id FROM dead_terms)")
        tx.execute("DELETE FROM term WHERE id IN (SELECT id FROM dead_terms)")
    return len(dead)


# ------------------------------------------------------------------ querying


@dataclass(slots=True)
class Neighbor:
    term_id: int
    name: str
    n: int             # co-occurrence count (as of the queried year, if any)
    first_year: int
    last_year: int


def neighbors(store: Store, term_id: int, *, min_n: int = 2,
              year_max: int | None = None, limit: int = 200) -> list[Neighbor]:
    """Terms co-occurring with `term_id`. With `year_max`, counts come from
    `cooc_year` and include only documents published on or before that year."""
    if year_max:
        sql = ("SELECT other, SUM(n), MIN(year), MAX(year) FROM ("
               " SELECT b AS other, n, year FROM cooc_year WHERE a=? AND year<=?"
               " UNION ALL"
               " SELECT a AS other, n, year FROM cooc_year WHERE b=? AND year<=?"
               ") GROUP BY other HAVING SUM(n)>=? ORDER BY SUM(n) DESC LIMIT ?")
        args = (term_id, year_max, term_id, year_max, min_n, limit)
    else:
        sql = ("SELECT other, n, first_year, last_year FROM ("
               " SELECT b AS other, n, first_year, last_year FROM cooc WHERE a=?"
               " UNION ALL"
               " SELECT a AS other, n, first_year, last_year FROM cooc WHERE b=?"
               ") WHERE n>=? ORDER BY n DESC LIMIT ?")
        args = (term_id, term_id, min_n, limit)
    rows = store.conn.execute(sql, args).fetchall()
    names = store.term_names([r[0] for r in rows])
    return [Neighbor(r[0], names.get(r[0], ""), int(r[1]), int(r[2] or 0), int(r[3] or 0))
            for r in rows]


def top_terms(store: Store, *, min_df: int = 3, limit: int = 5000) -> list[tuple[int, str, int]]:
    rows = store.conn.execute(
        "SELECT id, name, df FROM term WHERE df>=? ORDER BY df DESC LIMIT ?",
        (min_df, limit),
    ).fetchall()
    return [(r[0], r[1], r[2]) for r in rows]


def df_as_of(store: Store, year_max: int | None) -> tuple[dict[int, int], int]:
    """Document frequency per term, and total doc count, as of a year."""
    if not year_max:
        df = {r[0]: r[1] for r in store.conn.execute("SELECT id, df FROM term")}
        return df, max(1, store.doc_count())
    rows = store.conn.execute(
        "SELECT dt.term_id, COUNT(*) FROM doc_term dt JOIN doc d ON d.id = dt.doc_id "
        "WHERE d.year>0 AND d.year<=? GROUP BY dt.term_id", (year_max,),
    ).fetchall()
    return {r[0]: r[1] for r in rows}, max(1, store.doc_count(year_max=year_max))


def npmi(n_xy: int, df_x: int, df_y: int, n_docs: int) -> float:
    """Normalized pointwise mutual information in [-1, 1]. 0 = independent,
    1 = always together. Insensitive to how common each term is on its own,
    which is precisely why it suppresses hub vocabulary."""
    if n_xy <= 0 or df_x <= 0 or df_y <= 0:
        return -1.0
    p_xy = n_xy / n_docs
    p_x, p_y = df_x / n_docs, df_y / n_docs
    if p_xy >= 1.0:
        return 1.0
    return math.log(p_xy / (p_x * p_y)) / -math.log(p_xy)


def direct_cooc(conn, a: int, b: int, year_max: int | None = None) -> int:
    """Direct co-occurrence count of a pair, optionally as of a year."""
    lo, hi = min(a, b), max(a, b)
    if year_max:
        row = conn.execute(
            "SELECT COALESCE(SUM(n),0) FROM cooc_year WHERE a=? AND b=? AND year<=?",
            (lo, hi, year_max),
        ).fetchone()
    else:
        row = conn.execute("SELECT n FROM cooc WHERE a=? AND b=?", (lo, hi)).fetchone()
    return int(row[0]) if row else 0


_direct_cooc = direct_cooc  # backwards-compatible alias


def lexically_related(x: str, y: str) -> bool:
    """True if two terms share a word stem — "neural network" vs "neural
    networks", "omega-3" vs "omega-3 fatty". Such pairs are the same concept
    spelled twice, and any 'bridge' between them is vacuous."""
    tx = {w.rstrip("s") for w in x.split()}
    ty = {w.rstrip("s") for w in y.split()}
    return bool(tx & ty)


# ---------------------------------------------------------------- ABC bridge


@dataclass(slots=True)
class Bridge:
    a: int
    b: int              # the bridging term
    c: int
    a_name: str
    b_name: str
    c_name: str
    strength: float      # geometric mean of leg NPMIs, weighted by support
    direct_ac: int        # A-C co-occurrence as of the query year (0 = unseen)
    ab_first_year: int
    bc_first_year: int
    npmi_ab: float = 0.0
    npmi_bc: float = 0.0
    ab_docs: list[str] = field(default_factory=list)
    bc_docs: list[str] = field(default_factory=list)


def find_bridges(store: Store, *, seed_term: int | None = None,
                 year_max: int | None = None, min_leg_n: int = 3,
                 max_direct_ac: int = 0, limit: int = 200,
                 sample_bridges: int = 400, min_npmi: float = 0.1,
                 exclude_pairs: set[tuple[int, int]] | None = None) -> list[Bridge]:
    """Swanson ABC bridging: (A, B, C) where A-B and B-C are specifically
    associated (NPMI above `min_npmi`) but A-C has at most `max_direct_ac`
    direct co-occurrences — all evaluated as of `year_max` when given.

    `exclude_pairs` holds unordered (min, max) id pairs already proposed, so
    repeated calls surface new candidates instead of re-deriving old ones.
    """
    conn = store.conn
    df, n_docs = df_as_of(store, year_max)
    exclude = exclude_pairs or set()

    if seed_term is not None:
        b_candidates = [seed_term] + [
            n.term_id for n in neighbors(store, seed_term, min_n=min_leg_n,
                                         year_max=year_max, limit=50)]
    else:
        ranked = sorted(((tid, d) for tid, d in df.items() if d >= min_leg_n * 2),
                        key=lambda t: -t[1])
        b_candidates = [tid for tid, _ in ranked[:sample_bridges]]

    names: dict[int, str] = {}

    def name(tid: int) -> str:
        if tid not in names:
            names[tid] = store.term_name(tid)
        return names[tid]

    best: dict[tuple[int, int], Bridge] = {}
    for b_id in b_candidates:
        b_name = name(b_id)
        legs = []
        for nb in neighbors(store, b_id, min_n=min_leg_n, year_max=year_max, limit=80):
            names.setdefault(nb.term_id, nb.name)
            if lexically_related(nb.name, b_name):
                continue  # "network" bridging "neural network" says nothing
            score = npmi(nb.n, df.get(nb.term_id, 0), df.get(b_id, 0), n_docs)
            if score >= min_npmi:
                legs.append((nb, score))
        legs.sort(key=lambda t: -t[1])
        legs = legs[:40]  # pairwise scan is O(k^2) per hub
        for i in range(len(legs)):
            a, s_ab = legs[i]
            for j in range(i + 1, len(legs)):
                c, s_bc = legs[j]
                key = (min(a.term_id, c.term_id), max(a.term_id, c.term_id))
                if key in exclude or lexically_related(a.name, c.name):
                    continue
                direct = direct_cooc(conn, a.term_id, c.term_id, year_max)
                if direct > max_direct_ac:
                    continue
                strength = math.sqrt(s_ab * s_bc) * math.log1p(min(a.n, c.n))
                prev = best.get(key)
                if prev is None or strength > prev.strength:
                    best[key] = Bridge(
                        a=a.term_id, b=b_id, c=c.term_id, a_name=a.name,
                        b_name=b_name, c_name=c.name, strength=strength,
                        direct_ac=direct, ab_first_year=a.first_year,
                        bc_first_year=c.first_year, npmi_ab=s_ab, npmi_bc=s_bc,
                    )
    # Shortest (most general) phrasing first among equally strong bridges,
    # then collapse lexical variants: "raynaud cohorts raised <-> dosing
    # lowers" and "raynaud <-> dosing" are one finding, and without this a
    # handful of real bridges fill the whole top-k with n-gram permutations.
    ranked = sorted(best.values(), key=lambda x: (
        -round(x.strength, 6), x.a_name.count(" ") + x.c_name.count(" "), x.a_name, x.c_name))
    out: list[Bridge] = []
    for br in ranked:
        if any((lexically_related(br.a_name, k.a_name) and lexically_related(br.c_name, k.c_name))
               or (lexically_related(br.a_name, k.c_name) and lexically_related(br.c_name, k.a_name))
               for k in out):
            continue
        out.append(br)
        if len(out) >= limit:
            break
    for br in out:
        br.ab_docs = _docs_for_pair(conn, br.a, br.b, limit=3)
        br.bc_docs = _docs_for_pair(conn, br.b, br.c, limit=3)
    return out


def _docs_for_pair(conn, a: int, b: int, limit: int = 3) -> list[str]:
    rows = conn.execute(
        "SELECT dt1.doc_id FROM doc_term dt1 JOIN doc_term dt2 "
        "ON dt1.doc_id = dt2.doc_id WHERE dt1.term_id=? AND dt2.term_id=? LIMIT ?",
        (a, b, limit),
    ).fetchall()
    return [r[0] for r in rows]


# ------------------------------------------------------------- anomaly / gap


def gap_terms(store: Store, *, min_df: int = 4, max_degree_per_doc: float = 1.5,
              limit: int = 100) -> list[tuple[int, str, int]]:
    """Terms that are well attested (high df) but sparsely connected relative
    to their frequency — discussed a lot, integrated little.

    The threshold is relative (degree / df) rather than an absolute degree,
    because every term in a multi-term abstract co-occurs with dozens of
    others; an absolute cap of "3 neighbours" never fires on real data."""
    rows = store.conn.execute(
        "SELECT t.id, t.name, t.df, "
        "(SELECT COUNT(*) FROM cooc c WHERE (c.a=t.id OR c.b=t.id) AND c.n>=2) AS deg "
        "FROM term t WHERE t.df>=? ORDER BY t.df DESC LIMIT 2000",
        (min_df,),
    ).fetchall()
    scored = [(r[0], r[1], r[2], r[3] / max(1, r[2])) for r in rows]
    out = [(tid, nm, d) for tid, nm, d, ratio in scored if ratio <= max_degree_per_doc]
    out.sort(key=lambda t: t[2], reverse=True)
    return out[:limit]


def domain_terms(store: Store, keywords: Sequence[str], *, limit: int = 40) -> list[int]:
    """Resolve a domain description into term ids already present in the graph."""
    if not keywords:
        return []
    like_clauses = " OR ".join("name LIKE ?" for _ in keywords)
    args = [f"%{k.lower()}%" for k in keywords]
    rows = store.conn.execute(
        f"SELECT id FROM term WHERE {like_clauses} ORDER BY df DESC LIMIT ?",
        (*args, limit),
    ).fetchall()
    return [r[0] for r in rows]
