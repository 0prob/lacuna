"""The ledger: every document, idea, probe, verdict, comparison and reward.

Everything the engine learns lives here, so a run that dies at 3am resumes at 3:01
with nothing lost and no belief silently changed. SQLite in WAL mode is enough:
one writer, many readers, no server to babysit.

Schema conventions
------------------
* Ids are strings and stable; nothing is keyed on rowid across restarts.
* Anything a human might later want to argue with (a novelty probe, a check) gets
  its own row rather than being flattened into the idea, so evidence is never
  overwritten by a later, differently-configured run.
* Derived scores live on `idea` for fast ranking but are always recomputable from
  the evidence tables.
"""

from __future__ import annotations

import sqlite3
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence

from .types import (
    Arm, Check, ClaimClass, Doc, Idea, Novelty, NoveltyProbe, Seed, Status,
    Valuation, Verdict,
)
from .util import fingerprint, hamming, iso, jdump, jload, simhash, to_signed64, utcnow

SCHEMA_VERSION = 3

SCHEMA = """
PRAGMA journal_mode=WAL;
PRAGMA synchronous=NORMAL;
PRAGMA foreign_keys=ON;
PRAGMA busy_timeout=30000;

CREATE TABLE IF NOT EXISTS meta(k TEXT PRIMARY KEY, v TEXT);

-- ----------------------------------------------------------------- literature
CREATE TABLE IF NOT EXISTS doc(
    id           TEXT PRIMARY KEY,
    source       TEXT NOT NULL,
    native_id    TEXT NOT NULL,
    title        TEXT NOT NULL DEFAULT '',
    abstract     TEXT NOT NULL DEFAULT '',
    year         INTEGER NOT NULL DEFAULT 0,
    published    TEXT NOT NULL DEFAULT '',
    authors      TEXT NOT NULL DEFAULT '[]',
    venue        TEXT NOT NULL DEFAULT '',
    doi          TEXT NOT NULL DEFAULT '',
    url          TEXT NOT NULL DEFAULT '',
    concepts     TEXT NOT NULL DEFAULT '[]',
    citations    INTEGER NOT NULL DEFAULT 0,
    raw          TEXT NOT NULL DEFAULT '{}',
    harvested_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS doc_year   ON doc(year);
CREATE INDEX IF NOT EXISTS doc_source ON doc(source);
CREATE INDEX IF NOT EXISTS doc_doi    ON doc(doi) WHERE doi <> '';
CREATE INDEX IF NOT EXISTS doc_title_low ON doc(lower(title)) WHERE title <> '';

-- Terms are the vocabulary of the concept graph: normalised n-grams with the year
-- they were first seen, which is what makes time-sliced backtesting possible.
CREATE TABLE IF NOT EXISTS term(
    id         INTEGER PRIMARY KEY,
    name       TEXT UNIQUE NOT NULL,
    kind       TEXT NOT NULL DEFAULT 'ngram',
    df         INTEGER NOT NULL DEFAULT 0,
    first_year INTEGER NOT NULL DEFAULT 0,
    last_year  INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS term_df ON term(df DESC);

CREATE TABLE IF NOT EXISTS doc_term(
    doc_id  TEXT NOT NULL,
    term_id INTEGER NOT NULL,
    weight  REAL NOT NULL DEFAULT 1.0,
    PRIMARY KEY(doc_id, term_id)
) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS doc_term_term ON doc_term(term_id);

-- Undirected co-occurrence with a<b, carrying the first year the pair appeared.
-- `first_year` is the whole basis of retrospective validation: a pair that first
-- co-occurs in 2019 was a genuine prediction if proposed from 2015 data.
CREATE TABLE IF NOT EXISTS cooc(
    a          INTEGER NOT NULL,
    b          INTEGER NOT NULL,
    n          INTEGER NOT NULL DEFAULT 0,
    sent_n     INTEGER NOT NULL DEFAULT 0,
    first_year INTEGER NOT NULL DEFAULT 0,
    last_year  INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY(a, b)
) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS cooc_b ON cooc(b);
CREATE INDEX IF NOT EXISTS cooc_n ON cooc(n DESC);

-- Per-year co-occurrence counts. `cooc` alone cannot answer "how strong was
-- this pair as of year Y" (its `n` includes the future), and backtests that
-- use all-time counts leak the answer into the question.
CREATE TABLE IF NOT EXISTS cooc_year(
    a    INTEGER NOT NULL,
    b    INTEGER NOT NULL,
    year INTEGER NOT NULL,
    n    INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY(a, b, year)
) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS cooc_year_b ON cooc_year(b, year);

-- --------------------------------------------------------------------- ideas
CREATE TABLE IF NOT EXISTS idea(
    id              TEXT PRIMARY KEY,
    created_at      TEXT NOT NULL,
    iteration       INTEGER NOT NULL DEFAULT 0,
    operator        TEXT NOT NULL DEFAULT '',
    variant         TEXT NOT NULL DEFAULT '',
    arm             TEXT NOT NULL DEFAULT '',
    domain          TEXT NOT NULL DEFAULT '',
    title           TEXT NOT NULL DEFAULT '',
    statement       TEXT NOT NULL DEFAULT '',
    rationale       TEXT NOT NULL DEFAULT '',
    claim_class     TEXT NOT NULL DEFAULT 'unknown',
    status          TEXT NOT NULL DEFAULT 'new',
    novelty         REAL NOT NULL DEFAULT 0.5,
    novelty_lo      REAL NOT NULL DEFAULT 0.0,
    novelty_hi      REAL NOT NULL DEFAULT 1.0,
    novelty_verdict TEXT NOT NULL DEFAULT 'unscreened',
    verification    REAL NOT NULL DEFAULT 0.0,
    best_verdict    TEXT NOT NULL DEFAULT 'unverifiable',
    value           REAL NOT NULL DEFAULT 0.0,
    actionability   REAL NOT NULL DEFAULT 0.0,
    elo             REAL NOT NULL DEFAULT 1200.0,
    score           REAL NOT NULL DEFAULT 0.0,
    cost_usd        REAL NOT NULL DEFAULT 0.0,
    tokens          INTEGER NOT NULL DEFAULT 0,
    fingerprint     TEXT NOT NULL DEFAULT '',
    simhash         INTEGER NOT NULL DEFAULT 0,
    structured      TEXT NOT NULL DEFAULT '{}',
    seed            TEXT NOT NULL DEFAULT '{}',
    parents         TEXT NOT NULL DEFAULT '[]',
    tags            TEXT NOT NULL DEFAULT '[]',
    valuation       TEXT NOT NULL DEFAULT '{}',
    dup_of          TEXT
);
CREATE INDEX IF NOT EXISTS idea_status ON idea(status);
CREATE INDEX IF NOT EXISTS idea_score  ON idea(score DESC);
CREATE INDEX IF NOT EXISTS idea_op     ON idea(operator);
CREATE INDEX IF NOT EXISTS idea_iter   ON idea(iteration);
CREATE INDEX IF NOT EXISTS idea_fp     ON idea(fingerprint);

CREATE TABLE IF NOT EXISTS idea_simhash_band(
    band    INTEGER NOT NULL,
    key     INTEGER NOT NULL,
    idea_id TEXT NOT NULL REFERENCES idea(id) ON DELETE CASCADE,
    PRIMARY KEY(band, key, idea_id)
) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS idea_simhash_band_id ON idea_simhash_band(idea_id);

CREATE TABLE IF NOT EXISTS probe(
    id       INTEGER PRIMARY KEY,
    idea_id  TEXT NOT NULL REFERENCES idea(id) ON DELETE CASCADE,
    query    TEXT NOT NULL,
    source   TEXT NOT NULL,
    n_hits   INTEGER NOT NULL DEFAULT 0,
    top_sim  REAL NOT NULL DEFAULT 0.0,
    top_hits TEXT NOT NULL DEFAULT '[]',
    error    TEXT NOT NULL DEFAULT '',
    ran_at   TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS probe_idea ON probe(idea_id);

CREATE TABLE IF NOT EXISTS check_result(
    id             INTEGER PRIMARY KEY,
    idea_id        TEXT NOT NULL REFERENCES idea(id) ON DELETE CASCADE,
    verifier       TEXT NOT NULL,
    verdict        TEXT NOT NULL,
    confidence     REAL NOT NULL DEFAULT 0.0,
    detail         TEXT NOT NULL DEFAULT '',
    artifact       TEXT NOT NULL DEFAULT '',
    counterexample TEXT NOT NULL DEFAULT '',
    needs_llm      INTEGER NOT NULL DEFAULT 0,
    seconds        REAL NOT NULL DEFAULT 0.0,
    ran_at         TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS check_idea ON check_result(idea_id);
CREATE INDEX IF NOT EXISTS check_verifier ON check_result(verifier);

-- ------------------------------------------------------------------ learning
CREATE TABLE IF NOT EXISTS arm(
    id         TEXT PRIMARY KEY,
    operator   TEXT NOT NULL,
    domain     TEXT NOT NULL,
    pulls      INTEGER NOT NULL DEFAULT 0,
    reward_sum REAL NOT NULL DEFAULT 0.0,
    reward_sq  REAL NOT NULL DEFAULT 0.0,
    alpha      REAL NOT NULL DEFAULT 1.0,
    beta       REAL NOT NULL DEFAULT 4.0,
    cost_sum   REAL NOT NULL DEFAULT 0.0,
    last_used  TEXT NOT NULL DEFAULT '',
    enabled    INTEGER NOT NULL DEFAULT 1
);

CREATE TABLE IF NOT EXISTS trial(
    id        INTEGER PRIMARY KEY,
    ts        TEXT NOT NULL,
    iteration INTEGER NOT NULL DEFAULT 0,
    arm       TEXT NOT NULL,
    idea_id   TEXT,
    reward    REAL NOT NULL DEFAULT 0.0,
    cost      REAL NOT NULL DEFAULT 0.0,
    detail    TEXT NOT NULL DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS trial_arm ON trial(arm);
CREATE INDEX IF NOT EXISTS trial_ts  ON trial(ts);

-- MAP-Elites archive. One elite per behaviour cell keeps the population spread
-- across concept space instead of collapsing onto whatever scored well first.
CREATE TABLE IF NOT EXISTS elite(
    cell       TEXT NOT NULL,
    slot       INTEGER NOT NULL DEFAULT 0,
    idea_id    TEXT NOT NULL REFERENCES idea(id) ON DELETE CASCADE,
    fitness    REAL NOT NULL DEFAULT 0.0,
    descriptor TEXT NOT NULL DEFAULT '{}',
    updated_at TEXT NOT NULL,
    PRIMARY KEY(cell, slot)
) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS elite_fit ON elite(fitness DESC);

CREATE TABLE IF NOT EXISTS comparison(
    id      INTEGER PRIMARY KEY,
    ts      TEXT NOT NULL,
    a       TEXT NOT NULL,
    b       TEXT NOT NULL,
    winner  TEXT NOT NULL,
    judge   TEXT NOT NULL DEFAULT '',
    rubric  TEXT NOT NULL DEFAULT '',
    note    TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS comparison_a ON comparison(a);
CREATE INDEX IF NOT EXISTS comparison_b ON comparison(b);

-- Operator prompt/parameter variants, so the engine can improve its own methods
-- and be able to prove the new version is better than the old one.
CREATE TABLE IF NOT EXISTS variant(
    id         TEXT PRIMARY KEY,
    operator   TEXT NOT NULL,
    version    INTEGER NOT NULL DEFAULT 1,
    template   TEXT NOT NULL DEFAULT '',
    params     TEXT NOT NULL DEFAULT '{}',
    origin     TEXT NOT NULL DEFAULT 'builtin',
    created_at TEXT NOT NULL,
    pulls      INTEGER NOT NULL DEFAULT 0,
    reward_sum REAL NOT NULL DEFAULT 0.0,
    enabled    INTEGER NOT NULL DEFAULT 1,
    note       TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS variant_op ON variant(operator);

CREATE TABLE IF NOT EXISTS backtest(
    id          INTEGER PRIMARY KEY,
    ts          TEXT NOT NULL,
    cutoff_year INTEGER NOT NULL,
    method      TEXT NOT NULL,
    k           INTEGER NOT NULL,
    hits        INTEGER NOT NULL,
    n           INTEGER NOT NULL,
    precision_  REAL NOT NULL DEFAULT 0.0,
    baseline    REAL NOT NULL DEFAULT 0.0,
    lift        REAL NOT NULL DEFAULT 0.0,
    detail      TEXT NOT NULL DEFAULT '{}'
);

-- ------------------------------------------------------------------ bookkeeping
CREATE TABLE IF NOT EXISTS run(
    id         TEXT PRIMARY KEY,
    started    TEXT NOT NULL,
    ended      TEXT NOT NULL DEFAULT '',
    iterations INTEGER NOT NULL DEFAULT 0,
    ideas      INTEGER NOT NULL DEFAULT 0,
    survivors  INTEGER NOT NULL DEFAULT 0,
    cost_usd   REAL NOT NULL DEFAULT 0.0,
    tokens     INTEGER NOT NULL DEFAULT 0,
    note       TEXT NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS event(
    id   INTEGER PRIMARY KEY,
    ts   TEXT NOT NULL,
    kind TEXT NOT NULL,
    ref  TEXT NOT NULL DEFAULT '',
    data TEXT NOT NULL DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS event_kind ON event(kind);
CREATE INDEX IF NOT EXISTS event_ts   ON event(ts);

CREATE TABLE IF NOT EXISTS spend(
    day       TEXT PRIMARY KEY,
    usd       REAL NOT NULL DEFAULT 0.0,
    tokens    INTEGER NOT NULL DEFAULT 0,
    llm_calls INTEGER NOT NULL DEFAULT 0
);
"""

FTS_SCHEMA = """
CREATE VIRTUAL TABLE IF NOT EXISTS doc_fts USING fts5(
    doc_id UNINDEXED, title, abstract, tokenize='porter unicode61'
);
CREATE VIRTUAL TABLE IF NOT EXISTS idea_fts USING fts5(
    idea_id UNINDEXED, title, statement, tokenize='porter unicode61'
);
"""


class Store:
    """Thread-safe-enough SQLite wrapper. One connection per thread, WAL mode."""

    def __init__(self, path: str | Path):
        self.path = str(path)
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._local = threading.local()
        self._lock = threading.Lock()
        self._conns: list[sqlite3.Connection] = []
        self.has_fts = True
        self._init()

    # ------------------------------------------------------------ connection

    @property
    def conn(self) -> sqlite3.Connection:
        c = getattr(self._local, "conn", None)
        if c is None:
            c = sqlite3.connect(self.path, timeout=60, isolation_level=None)
            c.row_factory = sqlite3.Row
            c.execute("PRAGMA busy_timeout=30000")
            c.execute("PRAGMA foreign_keys=ON")
            self._local.conn = c
            with self._lock:
                self._conns.append(c)
        return c

    @contextmanager
    def tx(self) -> Iterator[sqlite3.Connection]:
        c = self.conn
        if c.in_transaction:
            sp = f"sp_{threading.get_ident()}"
            c.execute(f"SAVEPOINT {sp}")
            try:
                yield c
            except Exception:
                try:
                    c.execute(f"ROLLBACK TO SAVEPOINT {sp}")
                    c.execute(f"RELEASE SAVEPOINT {sp}")
                except sqlite3.Error:
                    pass
                raise
            else:
                c.execute(f"RELEASE SAVEPOINT {sp}")
            return
        c.execute("BEGIN IMMEDIATE")
        try:
            yield c
        except Exception:
            try:
                c.execute("ROLLBACK")
            except sqlite3.Error:
                pass
            raise
        else:
            c.execute("COMMIT")

    def _init(self) -> None:
        c = self.conn
        c.executescript(SCHEMA)
        try:
            c.executescript(FTS_SCHEMA)
        except sqlite3.OperationalError:
            # FTS5 absent: retrieval falls back to LIKE + the term index, which is
            # slower and blunter but not wrong.
            self.has_fts = False
        cur = c.execute("SELECT v FROM meta WHERE k='schema_version'").fetchone()
        if cur is None:
            c.execute("INSERT INTO meta(k,v) VALUES('schema_version',?)", (str(SCHEMA_VERSION),))
            c.execute("INSERT OR REPLACE INTO meta(k,v) VALUES('created_at',?)", (iso(),))
        elif int(cur[0]) != SCHEMA_VERSION:
            # Additive-only migrations: CREATE TABLE IF NOT EXISTS above already ran.
            c.execute("UPDATE meta SET v=? WHERE k='schema_version'", (str(SCHEMA_VERSION),))
        cooc_cols = {r[1] for r in c.execute("PRAGMA table_info(cooc)").fetchall()}
        if "sent_n" not in cooc_cols:
            c.execute("ALTER TABLE cooc ADD COLUMN sent_n INTEGER NOT NULL DEFAULT 0")
        has_bands = c.execute("SELECT 1 FROM idea_simhash_band LIMIT 1").fetchone()
        if not has_bands:
            rows = c.execute("SELECT id, simhash FROM idea WHERE simhash<>0").fetchall()
            if rows:
                band_rows = []
                for rid, sh in rows:
                    for b, k in _simhash_bands(int(sh)):
                        band_rows.append((b, k, rid))
                c.executemany(
                    "INSERT OR IGNORE INTO idea_simhash_band(band,key,idea_id) VALUES(?,?,?)",
                    band_rows,
                )

    def close(self) -> None:
        with self._lock:
            conns, self._conns = self._conns, []
        for c in conns:
            try:
                c.close()
            except sqlite3.Error:
                pass
        self._local.conn = None

    def __enter__(self) -> "Store":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # ---------------------------------------------------------------- kv meta

    def get_meta(self, key: str, default: Any = None) -> Any:
        row = self.conn.execute("SELECT v FROM meta WHERE k=?", (key,)).fetchone()
        return jload(row[0], fallback=default) if row else default

    def set_meta(self, key: str, value: Any) -> None:
        self.conn.execute(
            "INSERT INTO meta(k,v) VALUES(?,?) ON CONFLICT(k) DO UPDATE SET v=excluded.v",
            (key, jdump(value)),
        )

    def event(self, kind: str, ref: str = "", **data: Any) -> None:
        self.conn.execute(
            "INSERT INTO event(ts,kind,ref,data) VALUES(?,?,?,?)",
            (iso(), kind, ref, jdump(data)),
        )

    # --------------------------------------------------------------- documents

    def upsert_docs(self, docs: Iterable[Doc]) -> int:
        doc_list = list(docs)
        if not doc_list:
            return 0
        rows, fts = [], []
        seen_dois: set[str] = set()
        seen_titles: dict[tuple[str, int], str] = {}
        with self.tx() as c:
            for d in doc_list:
                doi_norm = (d.doi or "").strip().lower()
                title_norm = " ".join((d.title or "").lower().split())
                if doi_norm:
                    if doi_norm in seen_dois:
                        continue
                    existing = c.execute(
                        "SELECT id FROM doc WHERE lower(doi)=? AND id<>? LIMIT 1",
                        (doi_norm, d.id),
                    ).fetchone()
                    if existing:
                        continue
                    seen_dois.add(doi_norm)
                if len(title_norm) >= 25:
                    tkey = (title_norm, int(d.year or 0))
                    if tkey in seen_titles and seen_titles[tkey] != d.source:
                        continue
                    existing = c.execute(
                        "SELECT id, year, source FROM doc WHERE lower(title)=? AND id<>? LIMIT 1",
                        (title_norm, d.id),
                    ).fetchone()
                    if existing and existing[2] != d.source and (
                        not d.year or not existing[1] or abs(int(d.year) - int(existing[1])) <= 1
                    ):
                        continue
                    seen_titles.setdefault(tkey, d.source)
                rows.append((
                    d.id, d.source, d.native_id, d.title, d.abstract, int(d.year or 0),
                    d.published, jdump(d.authors), d.venue, d.doi, d.url,
                    jdump(d.concepts), int(d.citations or 0), jdump(d.raw), iso(),
                ))
                fts.append((d.id, d.title, d.abstract))
            if not rows:
                return 0
            before = c.execute("SELECT COUNT(*) FROM doc").fetchone()[0]
            c.executemany(
                "INSERT INTO doc(id,source,native_id,title,abstract,year,published,authors,"
                "venue,doi,url,concepts,citations,raw,harvested_at) "
                "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?) "
                "ON CONFLICT(id) DO UPDATE SET title=excluded.title, abstract=excluded.abstract,"
                " year=excluded.year, concepts=excluded.concepts, citations=excluded.citations,"
                " url=CASE WHEN excluded.url<>'' THEN excluded.url ELSE doc.url END",
                rows,
            )
            after = c.execute("SELECT COUNT(*) FROM doc").fetchone()[0]
            if self.has_fts:
                ids = [r[0] for r in fts]
                c.executemany("DELETE FROM doc_fts WHERE doc_id=?", [(i,) for i in ids])
                c.executemany("INSERT INTO doc_fts(doc_id,title,abstract) VALUES(?,?,?)", fts)
        return after - before

    def get_doc(self, doc_id: str) -> Doc | None:
        row = self.conn.execute("SELECT * FROM doc WHERE id=?", (doc_id,)).fetchone()
        return _row_to_doc(row) if row else None

    def docs(self, *, year_max: int | None = None, year_min: int | None = None,
             source: str | None = None, limit: int = 0, offset: int = 0) -> list[Doc]:
        sql = "SELECT * FROM doc WHERE 1=1"
        args: list[Any] = []
        if year_max is not None:
            sql += " AND year<=? AND year>0"
            args.append(year_max)
        if year_min is not None:
            sql += " AND year>=?"
            args.append(year_min)
        if source:
            sql += " AND source=?"
            args.append(source)
        sql += " ORDER BY year DESC, id"
        if limit:
            sql += f" LIMIT {int(limit)} OFFSET {int(offset)}"
        return [_row_to_doc(r) for r in self.conn.execute(sql, args)]

    def doc_count(self, year_max: int | None = None) -> int:
        if year_max is None:
            return self.conn.execute("SELECT COUNT(*) FROM doc").fetchone()[0]
        return self.conn.execute(
            "SELECT COUNT(*) FROM doc WHERE year<=? AND year>0", (year_max,)
        ).fetchone()[0]

    def search_docs(self, query: str, limit: int = 20) -> list[tuple[str, float]]:
        """Full-text search over harvested documents. Returns (doc_id, bm25-ish score)."""
        if self.has_fts:
            fts_q = _fts_query(query)
            if not fts_q:
                return []
            try:
                rows = self.conn.execute(
                    "SELECT doc_id, bm25(doc_fts, 3.0, 1.0) AS s FROM doc_fts "
                    "WHERE doc_fts MATCH ? ORDER BY s LIMIT ?",
                    (fts_q, limit),
                ).fetchall()
                # bm25() returns lower-is-better; map to a positive relevance.
                return [(r[0], -float(r[1])) for r in rows]
            except sqlite3.OperationalError:
                pass
        like = f"%{query[:120]}%"
        rows = self.conn.execute(
            "SELECT id, 1.0 FROM doc WHERE title LIKE ? OR abstract LIKE ? LIMIT ?",
            (like, like, limit),
        ).fetchall()
        return [(r[0], float(r[1])) for r in rows]

    # ------------------------------------------------------------------- terms

    def term_id(self, name: str, kind: str = "ngram", year: int = 0) -> int:
        c = self.conn
        row = c.execute("SELECT id FROM term WHERE name=?", (name,)).fetchone()
        if row:
            if year:
                c.execute(
                    "UPDATE term SET first_year=CASE WHEN first_year=0 OR ?<first_year "
                    "THEN ? ELSE first_year END, last_year=MAX(last_year,?) WHERE id=?",
                    (year, year, year, row[0]),
                )
            return int(row[0])
        c.execute(
            "INSERT OR IGNORE INTO term(name,kind,first_year,last_year) VALUES(?,?,?,?)",
            (name, kind, year, year),
        )
        row = c.execute("SELECT id FROM term WHERE name=?", (name,)).fetchone()
        return int(row[0])

    def term_name(self, tid: int) -> str:
        row = self.conn.execute("SELECT name FROM term WHERE id=?", (tid,)).fetchone()
        return row[0] if row else ""

    def term_names(self, tids: Sequence[int]) -> dict[int, str]:
        if not tids:
            return {}
        qs = ",".join("?" * len(tids))
        return {r[0]: r[1] for r in
                self.conn.execute(f"SELECT id,name FROM term WHERE id IN ({qs})", list(tids))}

    def lookup_term(self, name: str) -> int | None:
        row = self.conn.execute("SELECT id FROM term WHERE name=?", (name,)).fetchone()
        return int(row[0]) if row else None

    # ---------------------------------------------------------------- ideas

    def put_idea(self, idea: Idea) -> None:
        row = idea.to_row()
        row["fingerprint"] = fingerprint(idea.text())
        row["simhash"] = to_signed64(simhash(idea.text()))
        with self.tx() as c:
            c.execute(
                """INSERT INTO idea(id,created_at,iteration,operator,variant,arm,domain,title,
                   statement,rationale,claim_class,status,novelty,novelty_lo,novelty_hi,
                   novelty_verdict,verification,best_verdict,value,actionability,elo,score,
                   cost_usd,tokens,fingerprint,simhash,structured,seed,parents,tags,valuation)
                   VALUES(:id,:created_at,:iteration,:operator,:variant,:arm,:domain,:title,
                   :statement,:rationale,:claim_class,:status,:novelty,:novelty_lo,:novelty_hi,
                   :novelty_verdict,:verification,:best_verdict,:value,:actionability,:elo,:score,
                   :cost_usd,:tokens,:fingerprint,:simhash,:structured,:seed,:parents,:tags,
                   :valuation)
                   ON CONFLICT(id) DO UPDATE SET
                     status=excluded.status, novelty=excluded.novelty,
                     novelty_lo=excluded.novelty_lo, novelty_hi=excluded.novelty_hi,
                     novelty_verdict=excluded.novelty_verdict,
                     verification=excluded.verification, best_verdict=excluded.best_verdict,
                     value=excluded.value, actionability=excluded.actionability,
                     elo=excluded.elo, score=excluded.score, cost_usd=excluded.cost_usd,
                     tokens=excluded.tokens, structured=excluded.structured,
                     tags=excluded.tags, valuation=excluded.valuation,
                     title=excluded.title, statement=excluded.statement,
                     rationale=excluded.rationale, claim_class=excluded.claim_class,
                     fingerprint=excluded.fingerprint, simhash=excluded.simhash
                """,
                {
                    **row,
                    "structured": jdump(row["structured"]),
                    "seed": jdump(row["seed"]),
                    "parents": jdump(row["parents"]),
                    "tags": jdump(row["tags"]),
                    "valuation": jdump(idea.valuation),
                },
            )
            if self.has_fts:
                c.execute("DELETE FROM idea_fts WHERE idea_id=?", (idea.id,))
                c.execute("INSERT INTO idea_fts(idea_id,title,statement) VALUES(?,?,?)",
                          (idea.id, idea.title, idea.statement))
            c.execute("DELETE FROM idea_simhash_band WHERE idea_id=?", (idea.id,))
            c.executemany(
                "INSERT INTO idea_simhash_band(band,key,idea_id) VALUES(?,?,?)",
                [(b, k, idea.id) for b, k in _simhash_bands(row["simhash"])],
            )
            # Evidence rows are append-only and flagged in place, so re-saving an
            # idea never duplicates or destroys what an earlier run observed.
            new_probes = [p for p in idea.novelty.probes if not p.stored]
            for p in new_probes:
                c.execute(
                    "INSERT INTO probe(idea_id,query,source,n_hits,top_sim,top_hits,error,ran_at)"
                    " VALUES(?,?,?,?,?,?,?,?)",
                    (idea.id, p.query, p.source, p.n_hits, p.top_sim,
                     jdump(p.top_hits), p.error, p.ran_at),
                )
            new_checks = [ch for ch in idea.checks if not ch.stored]
            for ch in new_checks:
                c.execute(
                    "INSERT INTO check_result(idea_id,verifier,verdict,confidence,detail,"
                    "artifact,counterexample,needs_llm,seconds,ran_at) "
                    "VALUES(?,?,?,?,?,?,?,?,?,?)",
                    (idea.id, ch.verifier, ch.verdict.value, ch.confidence, ch.detail,
                     ch.artifact, ch.counterexample, int(ch.needs_llm), ch.seconds, ch.ran_at),
                )
        for p in new_probes:
            p.stored = True
        for ch in new_checks:
            ch.stored = True
        # Derived verification is recomputed from the persisted evidence, never from
        # whatever happened to be in memory — saving a lightly-loaded Idea must not
        # silently erase a verdict an earlier stage recorded.
        self.refresh_verification(idea.id)

    def refresh_verification(self, idea_id: str) -> tuple[float, str]:
        probe = Idea(id=idea_id)
        probe.checks = self.checks_for(idea_id)
        strength, verdict = probe.verification_strength, probe.best_verdict.value
        self.conn.execute(
            "UPDATE idea SET verification=?, best_verdict=? WHERE id=?",
            (strength, verdict, idea_id),
        )
        return strength, verdict

    def get_idea(self, idea_id: str, with_evidence: bool = True) -> Idea | None:
        row = self.conn.execute("SELECT * FROM idea WHERE id=?", (idea_id,)).fetchone()
        if not row:
            return None
        return self._row_to_idea(row, with_evidence=with_evidence)

    def resolve_idea_id(self, prefix: str) -> tuple[str | None, list[str]]:
        """Resolve an exact idea id or a unique prefix (with or without 'idea_').
        Returns (resolved_id, ambiguous_matches)."""
        exact = self.conn.execute("SELECT id FROM idea WHERE id=?", (prefix,)).fetchone()
        if exact:
            return exact[0], []
        patterns = [f"{prefix}%"]
        if not prefix.startswith("idea_"):
            patterns.append(f"idea_{prefix}%")
        matches: list[str] = []
        for pat in patterns:
            rows = self.conn.execute(
                "SELECT id FROM idea WHERE id LIKE ? ORDER BY created_at DESC LIMIT 10",
                (pat,),
            ).fetchall()
            for (rid,) in rows:
                if rid not in matches:
                    matches.append(rid)
        if len(matches) == 1:
            return matches[0], []
        return None, matches

    def search_ideas(self, query: str, limit: int = 20) -> list[Idea]:
        """Full-text search over generated ideas, ordered by relevance."""
        if self.has_fts:
            fts_q = _fts_query(query)
            if fts_q:
                try:
                    rows = self.conn.execute(
                        "SELECT i.* FROM idea_fts f JOIN idea i ON i.id = f.idea_id "
                        "WHERE idea_fts MATCH ? ORDER BY bm25(idea_fts, 3.0, 1.0) LIMIT ?",
                        (fts_q, limit),
                    ).fetchall()
                    return [self._row_to_idea(r, with_evidence=False) for r in rows]
                except sqlite3.OperationalError:
                    pass
        like = f"%{query[:120]}%"
        rows = self.conn.execute(
            "SELECT * FROM idea WHERE title LIKE ? OR statement LIKE ? OR rationale LIKE ? "
            "ORDER BY score DESC LIMIT ?",
            (like, like, like, limit),
        ).fetchall()
        return [self._row_to_idea(r, with_evidence=False) for r in rows]

    def ideas(self, *, status: str | Sequence[str] | None = None, operator: str | None = None,
              domain: str | None = None, min_score: float | None = None,
              order: str = "score DESC", limit: int = 50, offset: int = 0,
              with_evidence: bool = False) -> list[Idea]:
        sql = "SELECT * FROM idea WHERE 1=1"
        args: list[Any] = []
        if status:
            sts = [status] if isinstance(status, str) else list(status)
            sql += f" AND status IN ({','.join('?' * len(sts))})"
            args += sts
        if operator:
            sql += " AND operator=?"
            args.append(operator)
        if domain:
            sql += " AND domain=?"
            args.append(domain)
        if min_score is not None:
            sql += " AND score>=?"
            args.append(min_score)
        allowed = {"score DESC", "score ASC", "created_at DESC", "created_at ASC",
                   "elo DESC", "novelty DESC", "iteration DESC"}
        sql += f" ORDER BY {order if order in allowed else 'score DESC'}"
        if limit and limit > 0:
            sql += f" LIMIT {int(limit)} OFFSET {int(offset)}"
        return [self._row_to_idea(r, with_evidence=with_evidence)
                for r in self.conn.execute(sql, args)]

    def top_elites(self, limit: int = 6, *, exclude_ids: set[str] | None = None) -> list[Idea]:
        """Return distinct top-scoring archive elites (for global Elo calibration)."""
        rows = self.conn.execute(
            "SELECT DISTINCT idea_id FROM elite ORDER BY fitness DESC LIMIT ?",
            (max(1, limit * 2),),
        ).fetchall()
        out: list[Idea] = []
        skip = exclude_ids or set()
        for (iid,) in rows:
            if iid in skip:
                continue
            idea = self.get_idea(iid, with_evidence=False)
            if idea is not None:
                out.append(idea)
                skip.add(iid)
            if len(out) >= limit:
                break
        return out

    def count_ideas(self, status: str | None = None) -> int:
        if status:
            return self.conn.execute(
                "SELECT COUNT(*) FROM idea WHERE status=?", (status,)).fetchone()[0]
        return self.conn.execute("SELECT COUNT(*) FROM idea").fetchone()[0]

    def status_counts(self) -> dict[str, int]:
        return {r[0]: r[1] for r in
                self.conn.execute("SELECT status, COUNT(*) FROM idea GROUP BY status")}

    def find_similar_ideas(self, idea: Idea, max_hamming: int = 8,
                           limit: int = 20) -> list[tuple[str, int]]:
        """Near-duplicate lookup over stored simhashes using 9-band LSH for
        max_hamming <= 8 (exact by pigeonhole principle), falling back to a
        linear scan for wider thresholds."""
        h = to_signed64(simhash(idea.text()))
        out = []
        if max_hamming <= 8:
            bands = _simhash_bands(h)
            clauses = " OR ".join("(b.band=? AND b.key=?)" for _ in bands)
            args: list[Any] = []
            for b, k in bands:
                args.extend((b, k))
            args.append(idea.id)
            rows = self.conn.execute(
                f"SELECT DISTINCT i.id, i.simhash FROM idea_simhash_band b "
                f"JOIN idea i ON i.id = b.idea_id "
                f"WHERE ({clauses}) AND i.id<>? AND i.simhash<>0",
                args,
            )
        else:
            rows = self.conn.execute(
                "SELECT id, simhash FROM idea WHERE id<>? AND simhash<>0", (idea.id,)
            )
        for rid, rh in rows:
            d = hamming(h, int(rh))
            if d <= max_hamming:
                out.append((rid, d))
        out.sort(key=lambda t: t[1])
        return out[:limit]

    def idea_by_fingerprint(self, fp: str) -> str | None:
        row = self.conn.execute(
            "SELECT id FROM idea WHERE fingerprint=? LIMIT 1", (fp,)).fetchone()
        return row[0] if row else None

    def checks_for(self, idea_id: str) -> list[Check]:
        return [
            Check(
                verifier=r["verifier"], verdict=Verdict(r["verdict"]),
                confidence=r["confidence"], detail=r["detail"], artifact=r["artifact"],
                counterexample=r["counterexample"], seconds=r["seconds"],
                ran_at=r["ran_at"], needs_llm=bool(r["needs_llm"]), stored=True,
            )
            for r in self.conn.execute(
                "SELECT * FROM check_result WHERE idea_id=? ORDER BY id", (idea_id,))
        ]

    def probes_for(self, idea_id: str) -> list[NoveltyProbe]:
        out = []
        for r in self.conn.execute(
            "SELECT * FROM probe WHERE idea_id=? ORDER BY id", (idea_id,)
        ):
            p = NoveltyProbe(
                query=r["query"], source=r["source"], n_hits=r["n_hits"],
                top_sim=r["top_sim"], top_hits=jload(r["top_hits"], []) or [],
                ran_at=r["ran_at"], error=r["error"], stored=True,
            )
            out.append(p)
        return out

    def _row_to_idea(self, r: sqlite3.Row, with_evidence: bool = True) -> Idea:
        val = jload(r["valuation"], {}) or {}
        idea = Idea(
            id=r["id"], created_at=r["created_at"], iteration=r["iteration"],
            operator=r["operator"], variant=r["variant"], arm=r["arm"], domain=r["domain"],
            title=r["title"], statement=r["statement"], rationale=r["rationale"],
            claim_class=_safe_enum(ClaimClass, r["claim_class"], ClaimClass.UNKNOWN),
            structured=jload(r["structured"], {}) or {},
            parents=jload(r["parents"], []) or [],
            tags=jload(r["tags"], []) or [],
            status=_safe_enum(Status, r["status"], Status.NEW),
            score=r["score"], cost_usd=r["cost_usd"], tokens=r["tokens"],
            seed=Seed(**{k: v for k, v in (jload(r["seed"], {}) or {}).items()
                         if k in Seed.__slots__}),
            valuation=Valuation(**{k: v for k, v in val.items() if k in Valuation.__slots__}),
        )
        idea.novelty = Novelty(
            score=r["novelty"], lo=r["novelty_lo"], hi=r["novelty_hi"],
            verdict=r["novelty_verdict"],
        )
        if with_evidence:
            idea.novelty.probes = self.probes_for(idea.id)
            idea.novelty.sources_searched = sorted({p.source for p in idea.novelty.probes})
            nearest: list[dict] = []
            for p in idea.novelty.probes:
                nearest.extend(p.top_hits or [])
            nearest.sort(key=lambda h: -float(h.get("sim", 0)))
            idea.novelty.nearest = nearest[:8]
            idea.checks = self.checks_for(idea.id)
        return idea

    # ------------------------------------------------------------------- arms

    def get_arm(self, arm_id: str) -> Arm | None:
        r = self.conn.execute("SELECT * FROM arm WHERE id=?", (arm_id,)).fetchone()
        return _row_to_arm(r) if r else None

    def arms(self, enabled_only: bool = True) -> list[Arm]:
        sql = "SELECT * FROM arm" + (" WHERE enabled=1" if enabled_only else "")
        return [_row_to_arm(r) for r in self.conn.execute(sql)]

    def ensure_arm(self, operator: str, domain: str) -> Arm:
        arm_id = f"{operator}@{domain}"
        existing = self.get_arm(arm_id)
        if existing:
            return existing
        self.conn.execute(
            "INSERT OR IGNORE INTO arm(id,operator,domain) VALUES(?,?,?)",
            (arm_id, operator, domain),
        )
        return self.get_arm(arm_id)  # type: ignore[return-value]

    def update_arm(self, arm: Arm) -> None:
        self.conn.execute(
            "UPDATE arm SET pulls=?, reward_sum=?, reward_sq=?, alpha=?, beta=?, "
            "cost_sum=?, last_used=?, enabled=? WHERE id=?",
            (arm.pulls, arm.reward_sum, arm.reward_sq, arm.alpha, arm.beta,
             arm.cost_sum, arm.last_used or iso(), int(arm.enabled), arm.id),
        )

    def record_trial(self, arm_id: str, idea_id: str | None, reward: float,
                     cost: float = 0.0, iteration: int = 0, **detail: Any) -> None:
        self.conn.execute(
            "INSERT INTO trial(ts,iteration,arm,idea_id,reward,cost,detail) VALUES(?,?,?,?,?,?,?)",
            (iso(), iteration, arm_id, idea_id, reward, cost, jdump(detail)),
        )

    # -------------------------------------------------------------- comparisons

    def record_comparison(self, a: str, b: str, winner: str, judge: str = "",
                          rubric: str = "", note: str = "") -> None:
        self.conn.execute(
            "INSERT INTO comparison(ts,a,b,winner,judge,rubric,note) VALUES(?,?,?,?,?,?,?)",
            (iso(), a, b, winner, judge, rubric, note),
        )

    def comparison_count(self, idea_id: str) -> int:
        return self.conn.execute(
            "SELECT COUNT(*) FROM comparison WHERE a=? OR b=?", (idea_id, idea_id)
        ).fetchone()[0]

    def set_elo(self, idea_id: str, elo: float) -> None:
        self.conn.execute("UPDATE idea SET elo=? WHERE id=?", (elo, idea_id))

    # ------------------------------------------------------------------ spend

    def add_spend(self, usd: float = 0.0, tokens: int = 0, calls: int = 1) -> None:
        day = utcnow().date().isoformat()
        self.conn.execute(
            "INSERT INTO spend(day,usd,tokens,llm_calls) VALUES(?,?,?,?) "
            "ON CONFLICT(day) DO UPDATE SET usd=spend.usd+excluded.usd, "
            "tokens=spend.tokens+excluded.tokens, llm_calls=spend.llm_calls+excluded.llm_calls",
            (day, usd, tokens, calls),
        )

    def spend_today(self) -> dict:
        day = utcnow().date().isoformat()
        r = self.conn.execute("SELECT * FROM spend WHERE day=?", (day,)).fetchone()
        return dict(r) if r else {"day": day, "usd": 0.0, "tokens": 0, "llm_calls": 0}

    # ------------------------------------------------------------------ stats

    def summary(self) -> dict:
        c = self.conn
        out = {
            "docs": c.execute("SELECT COUNT(*) FROM doc").fetchone()[0],
            "terms": c.execute("SELECT COUNT(*) FROM term").fetchone()[0],
            "cooc_pairs": c.execute("SELECT COUNT(*) FROM cooc").fetchone()[0],
            "ideas": c.execute("SELECT COUNT(*) FROM idea").fetchone()[0],
            "checks": c.execute("SELECT COUNT(*) FROM check_result").fetchone()[0],
            "probes": c.execute("SELECT COUNT(*) FROM probe").fetchone()[0],
            "trials": c.execute("SELECT COUNT(*) FROM trial").fetchone()[0],
            "elites": c.execute("SELECT COUNT(*) FROM elite").fetchone()[0],
            "by_status": self.status_counts(),
            "spend_today": self.spend_today(),
            "db_bytes": Path(self.path).stat().st_size if Path(self.path).exists() else 0,
        }
        return out


# ------------------------------------------------------------------- helpers


def _simhash_bands(signed_h: int) -> list[tuple[int, int]]:
    """Split a 64-bit simhash into 9 non-overlapping bands (8x7-bit + 1x8-bit).
    By the pigeonhole principle, any two hashes within Hamming distance <= 8
    must share at least one identical band."""
    u = int(signed_h) & ((1 << 64) - 1)
    bands = [(b, (u >> (b * 7)) & 0x7F) for b in range(8)]
    bands.append((8, (u >> 56) & 0xFF))
    return bands


def _safe_enum(cls, value, default):
    try:
        return cls(value)
    except Exception:
        return default


def _row_to_doc(r: sqlite3.Row) -> Doc:
    return Doc(
        id=r["id"], source=r["source"], native_id=r["native_id"], title=r["title"],
        abstract=r["abstract"], year=r["year"], published=r["published"],
        authors=jload(r["authors"], []) or [], venue=r["venue"], doi=r["doi"], url=r["url"],
        concepts=jload(r["concepts"], []) or [], citations=r["citations"],
        raw=jload(r["raw"], {}) or {},
    )


def _row_to_arm(r: sqlite3.Row) -> Arm:
    return Arm(
        id=r["id"], operator=r["operator"], domain=r["domain"], pulls=r["pulls"],
        reward_sum=r["reward_sum"], reward_sq=r["reward_sq"], alpha=r["alpha"],
        beta=r["beta"], cost_sum=r["cost_sum"], last_used=r["last_used"],
        enabled=bool(r["enabled"]),
    )


_FTS_SAFE = set("abcdefghijklmnopqrstuvwxyz0123456789 -")


def _fts_query(text: str) -> str:
    """Turn free text into a safe FTS5 OR-query. FTS5 syntax errors are silent
    landmines, so every token is quoted and anything exotic is dropped."""
    words = [w for w in "".join(ch if ch.lower() in _FTS_SAFE else " "
                                for ch in (text or "").lower()).split() if len(w) > 2]
    if not words:
        return ""
    return " OR ".join(f'"{w}"' for w in words[:24])
