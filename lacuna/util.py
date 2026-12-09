"""Shared primitives: ids, hashing, time, rate limiting, cached HTTP, text handling.

Deliberately stdlib-only (plus numpy where it earns its place) so the engine keeps
running on a machine where `pip install` is not an option.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
import sqlite3
import sys
import threading
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
import zlib
from dataclasses import asdict, is_dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence

# --------------------------------------------------------------------------- time


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def iso(dt: datetime | None = None) -> str:
    return (dt or utcnow()).isoformat(timespec="seconds")


def parse_iso(text: str | None) -> datetime | None:
    if not text:
        return None
    try:
        dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return None
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def today() -> str:
    return utcnow().date().isoformat()


class Timer:
    """`with Timer() as t: ...` then `t.seconds`."""

    def __enter__(self) -> "Timer":
        self._t0 = time.perf_counter()
        self.seconds = 0.0
        return self

    def __exit__(self, *exc: Any) -> None:
        self.seconds = time.perf_counter() - self._t0


# ----------------------------------------------------------------------- identity


def sha(*parts: Any, n: int = 16) -> str:
    h = hashlib.sha256()
    for p in parts:
        h.update(str(p).encode("utf-8", "replace"))
        h.update(b"\x1f")
    return h.hexdigest()[:n]


def new_id(prefix: str) -> str:
    """Time-ordered, collision-resistant, human-scannable."""
    stamp = format(int(time.time() * 1000), "x")
    return f"{prefix}_{stamp}{os.urandom(3).hex()}"


# --------------------------------------------------------------------------- json


def jdump(obj: Any) -> str:
    def default(o: Any) -> Any:
        if is_dataclass(o) and not isinstance(o, type):
            return asdict(o)
        if isinstance(o, (set, frozenset)):
            return sorted(o)
        if isinstance(o, datetime):
            return o.isoformat()
        if hasattr(o, "tolist"):
            return o.tolist()
        return str(o)

    return json.dumps(obj, ensure_ascii=False, default=default, separators=(",", ":"))


def jload(text: str | bytes | None, fallback: Any = None) -> Any:
    if not text:
        return fallback if fallback is not None else None
    try:
        return json.loads(text)
    except Exception:
        return fallback if fallback is not None else None


def append_jsonl(path: str | Path, record: dict) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8") as fh:
        fh.write(jdump(record) + "\n")


# --------------------------------------------------------------------------- text

_WS = re.compile(r"\s+")
_TAG = re.compile(r"<[^>]{1,200}>")
_LATEX_CMD = re.compile(r"\\[a-zA-Z]+\s*")
_NONWORD = re.compile(r"[^a-z0-9\s\-/+]")

STOPWORDS = frozenset("""
a about above after again against all also am an and any are aren as at be because been
before being below between both but by can cannot could did do does doing don down during
each few for from further had has have having he her here hers herself him himself his how
however i if in into is it its itself just me more most must my myself no nor not now of off
on once only or other ought our ours ourselves out over own same she should so some such than
that the their theirs them themselves then there these they this those through to too under
until up very was we were what when where which while who whom why will with would you your
yours yourself yourselves via using used use based new novel propose proposed proposal paper
study studies result results show shows shown method methods approach approaches model models
system systems data analysis two three one first second third given respectively et al fig
figure table section appendix arxiv preprint abstract introduction conclusion however thus
therefore towards toward within without across among between during
""".split()) | frozenset("""
signal signals sensing sensor sensors component components sparse sparsity
level levels rate rates value values case cases type types form forms group
groups process processes system systems part parts point points area areas
factor factors effect effects change changes number numbers time times
period periods day days year years week weeks month months clinical general
common various specific certain particular different similar related
significant important effective potential possible actual current recent
prior previous existing known standard typical multiple single individual
overall total high low large small major minor primary secondary
""".split())


def norm_ws(text: str | None) -> str:
    return _WS.sub(" ", (text or "").strip())


def clean_text(text: str | None, max_chars: int = 0) -> str:
    """Strip markup and LaTeX noise from abstracts without destroying meaning."""
    if not text:
        return ""
    t = unicodedata.normalize("NFKC", text)
    t = _TAG.sub(" ", t)
    t = t.replace("$", " ").replace("\\\\", " ")
    t = _LATEX_CMD.sub(" ", t)
    t = norm_ws(t)
    if max_chars and len(t) > max_chars:
        t = t[:max_chars].rsplit(" ", 1)[0] + " …"
    return t


def tokens(text: str, min_chars: int = 3) -> list[str]:
    t = unicodedata.normalize("NFKD", (text or "").lower())
    t = _NONWORD.sub(" ", t)
    return [w for w in t.split() if len(w) >= min_chars and w not in STOPWORDS]


def ngrams(words: Sequence[str], n_max: int = 3) -> Iterator[str]:
    for n in range(1, n_max + 1):
        for i in range(len(words) - n + 1):
            yield " ".join(words[i:i + n])


def fingerprint(text: str, k: int = 5) -> str:
    """Order-insensitive content fingerprint for exact-ish dedup."""
    ws = sorted(set(tokens(text)))
    return sha(" ".join(ws[:200]), n=20)


def simhash(text: str, bits: int = 64) -> int:
    """Charikar simhash over token shingles. Hamming distance ~ textual similarity."""
    ws = tokens(text)
    if not ws:
        return 0
    shingles = list(ngrams(ws, 2)) or ws
    acc = [0] * bits
    for sh in shingles:
        h = int.from_bytes(hashlib.blake2b(sh.encode(), digest_size=8).digest(), "big")
        for i in range(bits):
            acc[i] += 1 if (h >> i) & 1 else -1
    out = 0
    for i in range(bits):
        if acc[i] > 0:
            out |= 1 << i
    return out


def to_signed64(x: int) -> int:
    """SQLite INTEGER is signed 64-bit; a raw 64-bit simhash overflows it."""
    x &= (1 << 64) - 1
    return x - (1 << 64) if x >= (1 << 63) else x


def hamming(a: int, b: int) -> int:
    return bin((a ^ b) & ((1 << 64) - 1)).count("1")


def jaccard(a: Iterable[str], b: Iterable[str]) -> float:
    sa, sb = set(a), set(b)
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def truncate(text: str, n: int) -> str:
    text = text or ""
    return text if len(text) <= n else text[: n - 1] + "…"


# ------------------------------------------------------------------------ logging


def get_logger(name: str = "lacuna", path: str | Path | None = None,
               level: int = logging.INFO) -> logging.Logger:
    """Handlers live only on the root "lacuna" logger; module loggers
    ("lacuna.llm", ...) propagate to it. Attaching handlers to both printed
    every message twice."""
    root = logging.getLogger("lacuna")
    if not getattr(root, "_lacuna_configured", False):
        root.setLevel(level)
        sh = logging.StreamHandler(sys.stderr)
        sh.setFormatter(logging.Formatter(
            "%(asctime)s %(levelname).1s %(name)s: %(message)s", "%H:%M:%S"))
        root.addHandler(sh)
        root._lacuna_configured = True  # type: ignore[attr-defined]
    if path and not getattr(root, "_lacuna_file", None):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(path, encoding="utf-8")
        fh.setFormatter(logging.Formatter("%(asctime)s %(levelname).1s %(name)s: %(message)s"))
        root.addHandler(fh)
        root._lacuna_file = str(path)  # type: ignore[attr-defined]
    return logging.getLogger(name)


# -------------------------------------------------------------------- rate limits


class RateLimiter:
    """Process-wide minimum interval between calls, per key. Thread safe.

    Politeness here is not optional: arXiv bans, OpenAlex demotes you out of the
    polite pool, and Semantic Scholar 429s within a handful of unthrottled calls.
    """

    _lock = threading.Lock()
    _last: dict[str, float] = {}

    @classmethod
    def wait(cls, key: str, min_interval: float) -> float:
        if min_interval <= 0:
            return 0.0
        with cls._lock:
            now = time.monotonic()
            prev = cls._last.get(key, 0.0)
            delay = max(0.0, prev + min_interval - now)
            cls._last[key] = now + delay
        if delay:
            time.sleep(delay)
        return delay


def backoff_sleep(attempt: int, base: float = 1.0, cap: float = 60.0) -> None:
    delay = min(cap, base * (2 ** attempt))
    # Deterministic jitter keeps parallel workers from resonating without needing RNG state.
    jitter = (int.from_bytes(os.urandom(2), "big") / 65535.0) * 0.3 * delay
    time.sleep(delay + jitter)


# ------------------------------------------------------------------- cached HTTP


class HttpCache:
    """SQLite-backed HTTP GET cache. Compressed bodies, TTL, negative caching.

    Kept in its own database file so it can be deleted without touching the ledger.
    """

    def __init__(self, path: str | Path, ttl_days: int = 30):
        self.path = str(path)
        self.ttl = timedelta(days=ttl_days)
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._local = threading.local()
        self._lock = threading.Lock()
        self._conns: list[sqlite3.Connection] = []
        self._init()

    def _conn(self) -> sqlite3.Connection:
        c = getattr(self._local, "conn", None)
        if c is None:
            c = sqlite3.connect(self.path, timeout=30)
            c.execute("PRAGMA journal_mode=WAL")
            c.execute("PRAGMA synchronous=NORMAL")
            self._local.conn = c
            with self._lock:
                self._conns.append(c)
        return c

    def close(self) -> None:
        with self._lock:
            conns, self._conns = self._conns, []
        for c in conns:
            try:
                c.close()
            except sqlite3.Error:
                pass
        self._local.conn = None

    def __enter__(self) -> "HttpCache":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def _init(self) -> None:
        self._conn().executescript(
            """
            CREATE TABLE IF NOT EXISTS http(
                url TEXT PRIMARY KEY,
                fetched_at TEXT NOT NULL,
                status INTEGER NOT NULL,
                body BLOB
            );
            CREATE INDEX IF NOT EXISTS http_fetched ON http(fetched_at);
            """
        )
        self._conn().commit()

    def get(self, url: str) -> tuple[int, bytes] | None:
        row = self._conn().execute(
            "SELECT fetched_at, status, body FROM http WHERE url=?", (url,)
        ).fetchone()
        if not row:
            return None
        when = parse_iso(row[0])
        if when is None or utcnow() - when > self.ttl:
            return None
        try:
            body = zlib.decompress(row[2]) if row[2] else b""
        except zlib.error:
            return None
        return int(row[1]), body

    def put(self, url: str, status: int, body: bytes) -> None:
        blob = zlib.compress(body, 6) if body else b""
        c = self._conn()
        c.execute(
            "INSERT INTO http(url,fetched_at,status,body) VALUES(?,?,?,?) "
            "ON CONFLICT(url) DO UPDATE SET fetched_at=excluded.fetched_at,"
            "status=excluded.status, body=excluded.body",
            (url, iso(), status, blob),
        )
        c.commit()

    def prune(self, days: int | None = None) -> int:
        cutoff = iso(utcnow() - timedelta(days=days if days is not None else self.ttl.days))
        c = self._conn()
        n = c.execute("DELETE FROM http WHERE fetched_at < ?", (cutoff,)).rowcount
        c.commit()
        c.execute("VACUUM")
        return n

    def stats(self) -> dict:
        row = self._conn().execute(
            "SELECT COUNT(*), COALESCE(SUM(LENGTH(body)),0) FROM http"
        ).fetchone()
        return {"entries": row[0], "compressed_bytes": row[1], "path": self.path}


class HttpError(RuntimeError):
    def __init__(self, url: str, status: int, body: str = ""):
        super().__init__(f"HTTP {status} for {url}: {truncate(body, 300)}")
        self.url, self.status, self.body = url, status, body


def http_get(
    url: str,
    *,
    params: dict | None = None,
    headers: dict | None = None,
    cache: HttpCache | None = None,
    rate_key: str | None = None,
    min_interval: float = 0.0,
    timeout: float = 45.0,
    retries: int = 3,
    accept: str = "application/json",
    user_agent: str = "lacuna/0.1",
    use_cache: bool = True,
) -> bytes:
    """GET with caching, rate limiting, and retry on transient failure.

    Raises HttpError on a non-retryable or exhausted failure.
    """
    if params:
        clean = {k: v for k, v in params.items() if v not in (None, "")}
        url = f"{url}{'&' if '?' in url else '?'}{urllib.parse.urlencode(clean, doseq=True)}"

    if cache is not None and use_cache:
        hit = cache.get(url)
        if hit is not None:
            status, body = hit
            if status >= 400:
                raise HttpError(url, status, "(cached failure)")
            return body

    req_headers = {
        "User-Agent": user_agent,
        "Accept": accept,
        "Accept-Encoding": "gzip, deflate",
        **(headers or {}),
    }

    last: Exception | None = None
    for attempt in range(retries + 1):
        RateLimiter.wait(rate_key or urllib.parse.urlparse(url).netloc, min_interval)
        req = urllib.request.Request(url, headers=req_headers)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read()
                enc = (resp.headers.get("Content-Encoding") or "").lower()
                if enc == "gzip":
                    raw = zlib.decompress(raw, 16 + zlib.MAX_WBITS)
                elif enc == "deflate":
                    raw = zlib.decompress(raw)
                if cache is not None and use_cache:
                    cache.put(url, resp.status, raw)
                return raw
        except urllib.error.HTTPError as exc:  # noqa: PERF203
            body = ""
            try:
                body = exc.read().decode("utf-8", "replace")[:500]
            except Exception:
                pass
            last = HttpError(url, exc.code, body)
            if exc.code in (429, 500, 502, 503, 504) and attempt < retries:
                # Honour Retry-After when the server bothers to send one.
                ra = exc.headers.get("Retry-After") if exc.headers else None
                if ra and ra.isdigit():
                    time.sleep(min(20, int(ra)))  # long waits belong to the circuit breaker
                else:
                    backoff_sleep(attempt, base=2.0)
                continue
            if cache is not None and use_cache and exc.code in (400, 404, 410):
                cache.put(url, exc.code, b"")  # negative-cache permanent failures
            raise last
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last = exc
            if attempt < retries:
                backoff_sleep(attempt)
                continue
            raise HttpError(url, 0, str(exc)) from exc
    raise last if isinstance(last, Exception) else HttpError(url, 0, "unknown")


def http_json(url: str, **kw: Any) -> Any:
    return jload(http_get(url, **kw).decode("utf-8", "replace"), fallback={})


# ------------------------------------------------------------------------- numeric


def clamp(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, x))


def logistic(x: float, k: float = 1.0, x0: float = 0.0) -> float:
    try:
        return 1.0 / (1.0 + math.exp(-k * (x - x0)))
    except OverflowError:
        return 0.0 if x < x0 else 1.0


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Binomial confidence interval that behaves at n=0 and n=1, unlike the normal one."""
    if n <= 0:
        return (0.0, 1.0)
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(max(0.0, p * (1 - p) / n + z * z / (4 * n * n))) / denom
    return (clamp(centre - half), clamp(centre + half))


def reciprocal_rank_fusion(rankings: Sequence[Sequence[str]], k: int = 60) -> dict[str, float]:
    """RRF: robust rank aggregation that needs no score calibration across sources."""
    out: dict[str, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            out[item] = out.get(item, 0.0) + 1.0 / (k + rank)
    return out


def softmax(xs: Sequence[float], temperature: float = 1.0) -> list[float]:
    if not xs:
        return []
    t = max(1e-6, temperature)
    m = max(xs)
    exps = [math.exp((x - m) / t) for x in xs]
    total = sum(exps) or 1.0
    return [e / total for e in exps]


def chunked(items: Sequence[Any], size: int) -> Iterator[list]:
    step = max(1, size)
    for i in range(0, len(items), step):
        yield list(items[i:i + step])
