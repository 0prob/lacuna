"""`lacuna` command-line entry point.

Subcommands, each a thin wrapper over the modules above:

  lacuna init              scaffold a working directory
  lacuna doctor             check backends, corpus reachability, DB health
  lacuna harvest QUERY...   pull literature into the ledger
  lacuna run                run N iterations / for T seconds
  lacuna digest              render the ranked top-N
  lacuna why IDEA_ID         render a full dossier for one idea
  lacuna top                 list top ideas as a table
  lacuna backtest             time-sliced retrospective validation
  lacuna arms                 scheduler arm report
  lacuna status                one-screen health summary
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from . import __version__
from .backtest import run_backtest, suggest_cutoffs, sweep
from .config import ensure_dirs, load
from .digest import render_digest, render_dossier
from .engine import Engine
from .graph import index_new_docs
from .llm import get_llm
from .store import Store
from .util import get_logger

log = get_logger("lacuna.cli")


def _engine(args) -> Engine:
    cfg = load(args.root)
    ensure_dirs(cfg)
    log_path = Path(cfg.paths.logs) / "lacuna.log"
    get_logger("lacuna", path=log_path)
    return Engine(cfg)


def cmd_init(args) -> int:
    cfg = load(args.root)
    ensure_dirs(cfg)
    with Store(cfg.paths.db):
        pass
    print(f"Initialized Lacuna at {cfg.root}")
    print(f"  db:     {cfg.paths.db}")
    print(f"  cache:  {cfg.paths.cache_db}")
    print(f"  logs:   {cfg.paths.logs}")
    if not cfg.identity.mailto:
        print("\nSet identity.mailto in lacuna.yaml (or LACUNA_IDENTITY__MAILTO env var) "
             "before harvesting — OpenAlex/Crossref rate limits depend on it.")
    return 0


def cmd_doctor(args) -> int:
    cfg = load(args.root)
    ensure_dirs(cfg)
    with Store(cfg.paths.db) as store:
        return _run_doctor(cfg, store)


def _run_doctor(cfg, store: Store) -> int:
    llm = get_llm(cfg, store)
    print(f"Lacuna v{__version__}  root={cfg.root}")
    print(f"\nLLM backends (configured order: {cfg.llm.backends}):")
    report = llm.doctor()  # live-probes each backend; run it exactly once
    for entry in report:
        status = "LIVE" if entry["live"] else ("configured" if entry["configured"] else "absent")
        print(f"  {entry['backend']:14s} {status:12s} {entry['detail']}")
    if not any(e["live"] for e in report):
        print("  -> no live LLM backend. Lacuna runs fully on deterministic operators "
             "(abc_bridge, isolated_gap, morphological_combo); LLM-assisted operators "
             "and the judge panel are disabled but nothing crashes.")
    print(f"\nCorpus sources (active: {list(cfg.corpus.sources)}):")
    active_sources = set(cfg.corpus.sources)
    import urllib.request
    for name, url in [("arxiv", "https://export.arxiv.org/api/query?search_query=all:test&max_results=1"),
                      ("openalex", "https://api.openalex.org/works?per-page=1"),
                      ("crossref", "https://api.crossref.org/works?rows=1"),
                      ("wikipedia", "https://en.wikipedia.org/w/api.php?action=query&format=json"),
                      ("pubmed", "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/einfo.fcgi?db=pubmed&retmode=json"),
                      ("europepmc", "https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=test&pageSize=1&format=json"),
                      ("clinicaltrials", "https://clinicaltrials.gov/api/v2/version")]:
        tag = "active" if name in active_sources else "optional"
        try:
            req = urllib.request.Request(url, headers={"User-Agent": cfg.identity.user_agent})
            with urllib.request.urlopen(req, timeout=8) as r:
                print(f"  {name:14s} [{tag:8s}] reachable (HTTP {r.status})")
        except Exception as exc:
            print(f"  {name:14s} [{tag:8s}] UNREACHABLE ({exc})")
    s = store.summary()
    print(f"\nStore: {cfg.paths.db}")
    print(f"  {s['docs']} docs | {s['terms']} terms | {s['cooc_pairs']} co-occurrence "
         f"pairs | {s['ideas']} ideas | {s['db_bytes']/1e6:.1f} MB")
    if not cfg.identity.mailto:
        print("\nWARNING: identity.mailto is empty. Set it before sustained harvesting.")
    return 0


def cmd_harvest(args) -> int:
    eng = _engine(args)
    queries = args.query or []
    if args.file:
        queries += [ln.strip() for ln in Path(args.file).read_text().splitlines() if ln.strip()]
    if not queries:
        print("no queries given (pass QUERY... or --file)", file=sys.stderr)
        return 2
    stats = eng.harvest(queries, sources=args.sources, per_query=args.limit,
                        year_min=args.year_min, year_max=args.year_max)
    print(f"harvested: {stats}")
    return 0


def cmd_run(args) -> int:
    eng = _engine(args)
    if args.arxiv_feed:
        _refresh_from_arxiv(eng, args.arxiv_feed)
    t0 = time.time()

    def on_step(r):
        print(f"[{r.iteration}] {r.arm:30s} gen={r.generated:2d} dup={r.duplicates:2d} "
             f"surv={r.survivors:2d} promoted={r.promoted:2d} ${r.cost_usd:.4f} "
             f"{r.seconds:5.1f}s  {r.note}")

    results = eng.run(iterations=args.iterations, seconds=args.seconds, on_step=on_step,
                      active_harvest=args.active_harvest)
    elapsed = time.time() - t0
    total_ideas = sum(r.generated for r in results)
    total_survivors = sum(r.survivors for r in results)
    total_cost = sum(r.cost_usd for r in results)
    print(f"\n{len(results)} iterations in {elapsed:.1f}s | {total_ideas} generated | "
         f"{total_survivors} survived screening | ${total_cost:.4f} spent")
    return 0


def _refresh_from_arxiv(eng: Engine, categories: list[str]) -> None:
    from .corpus import ArxivSource
    src = ArxivSource(eng.cfg, eng.corpus.cache)
    for cat in categories:
        docs = src.listing(cat, limit=100)
        n = eng.store.upsert_docs(docs)
        print(f"arxiv:{cat} listing: {len(docs)} fetched, {n} new")
    index_new_docs(eng.store, eng.cfg)


def cmd_digest(args) -> int:
    eng = _engine(args)
    text = render_digest(eng.store, eng.cfg, limit=args.limit)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
        print(f"wrote {args.out}")
    else:
        print(text)
    return 0


def cmd_why(args) -> int:
    eng = _engine(args)
    print(render_dossier(eng.store, args.idea_id))
    return 0


def cmd_top(args) -> int:
    eng = _engine(args)
    ideas = eng.store.ideas(order="score DESC", limit=args.limit,
                            status=args.status.split(",") if args.status else None)
    if not ideas:
        print("(no ideas yet)")
        return 0
    print(f"{'score':>6} {'nov':>5} {'ver':>5} {'status':<10} {'op':<20} title")
    for i in ideas:
        print(f"{i.score:6.3f} {i.novelty.score:5.2f} {i.verification_strength:5.2f} "
             f"{i.status.value:<10} {i.operator[:20]:<20} {i.title[:70]}  [{i.id}]")
    return 0


def cmd_arms(args) -> int:
    eng = _engine(args)
    for row in eng.bandit.report():
        flag = "" if row["enabled"] else " (disabled)"
        print(f"{row['mean']:.3f}  n={row['pulls']:<4d} ${row['cost_sum']:.4f}  "
             f"{row['arm']}{flag}")
    return 0


def cmd_backtest(args) -> int:
    eng = _engine(args)
    cutoffs = args.cutoff or suggest_cutoffs(eng.store, n=args.n)
    if not cutoffs:
        print("not enough year-spread in the corpus for a meaningful backtest; "
             "harvest more (older) literature first", file=sys.stderr)
        return 1
    results = sweep(eng.store, eng.cfg, cutoffs=cutoffs, k=args.k)
    print(f"{'cutoff':>7} {'precision':>10} {'baseline':>9} {'lift':>6} {'hits/n':>8}")
    for r in results:
        print(f"{r.cutoff_year:7d} {r.precision:10.3f} {r.baseline:9.3f} "
             f"{r.lift:6.2f}x {r.hits:3d}/{r.n:<3d}")
        for h in r.examples_hit[:3]:
            print(f"          hit:  {h}")
    return 0


def cmd_status(args) -> int:
    eng = _engine(args)
    s = eng.store.summary()
    print(f"Lacuna v{__version__}  root={eng.cfg.root}  iteration={eng.iteration}")
    print(f"docs={s['docs']}  terms={s['terms']}  cooc={s['cooc_pairs']}  "
         f"ideas={s['ideas']}  checks={s['checks']}")
    print(f"by status: {s['by_status']}")
    print(f"spend today: ${s['spend_today']['usd']:.4f} "
         f"({s['spend_today']['llm_calls']} llm calls, {s['spend_today']['tokens']} tokens)")
    print(f"llm backend: {eng.llm.backend.name}  enabled={eng.llm.enabled}")
    return 0


_RATINGS = {
    "useful":    (0.95, "promoted"),
    "promising": (0.75, "survivor"),
    "trivial":   (0.10, "parked"),
    "known":     (0.02, "known"),
    "wrong":     (0.05, "refuted"),
}


def cmd_rate(args) -> int:
    from .types import Status
    eng = _engine(args)
    idea = eng.store.get_idea(args.idea_id, with_evidence=False)
    if idea is None:
        print(f"no such idea: {args.idea_id}", file=sys.stderr)
        return 1
    reward, status_val = _RATINGS[args.rating]
    idea.status = Status(status_val)
    tag = f"human:{args.rating}"
    if tag not in idea.tags:
        idea.tags.append(tag)
    eng.store.put_idea(idea)
    eng.store.event("human_rating", ref=idea.id, rating=args.rating,
                    reward=reward, note=args.note or "")
    arm = eng.store.get_arm(idea.arm) if idea.arm else None
    if arm is not None:
        eng.bandit.update(arm, reward, 0.0, idea.iteration,
                          idea_id=idea.id, source="human_rating", rating=args.rating)
    print(f"rated {idea.id} -> {args.rating} (status={idea.status.value}, reward={reward:.2f})")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="lacuna", description="Lacuna discovery engine")
    p.add_argument("--root", default=None, help="working directory (default: auto-detect)")
    p.add_argument("--debug", action="store_true", help="re-raise exceptions with traceback")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("init").set_defaults(fn=cmd_init)
    sub.add_parser("doctor").set_defaults(fn=cmd_doctor)
    sub.add_parser("status").set_defaults(fn=cmd_status)
    sub.add_parser("arms").set_defaults(fn=cmd_arms)

    h = sub.add_parser("harvest")
    h.add_argument("query", nargs="*")
    h.add_argument("--file", help="file of newline-separated queries")
    h.add_argument("--sources", nargs="*", default=None)
    h.add_argument("--limit", type=int, default=100)
    h.add_argument("--year-min", type=int, default=None)
    h.add_argument("--year-max", type=int, default=None)
    h.set_defaults(fn=cmd_harvest)

    r = sub.add_parser("run")
    r.add_argument("--iterations", type=int, default=None)
    r.add_argument("--seconds", type=float, default=None)
    r.add_argument("--arxiv-feed", nargs="*", default=None,
                   help="arXiv category codes to pull fresh listings from before running, "
                        "e.g. cs.LG q-bio.NC")
    r.add_argument("--active-harvest", action="store_true",
                   help="harvest targeted literature for top surviving bridge endpoints")
    r.set_defaults(fn=cmd_run)

    d = sub.add_parser("digest")
    d.add_argument("--limit", type=int, default=None)
    d.add_argument("--out", default=None)
    d.set_defaults(fn=cmd_digest)

    w = sub.add_parser("why")
    w.add_argument("idea_id")
    w.set_defaults(fn=cmd_why)

    t = sub.add_parser("top")
    t.add_argument("--limit", type=int, default=20)
    t.add_argument("--status", default=None)
    t.set_defaults(fn=cmd_top)

    b = sub.add_parser("backtest")
    b.add_argument("--cutoff", type=int, nargs="*", default=None)
    b.add_argument("--n", type=int, default=3)
    b.add_argument("--k", type=int, default=50)
    b.set_defaults(fn=cmd_backtest)

    rt = sub.add_parser("rate", help="record human feedback on an idea and update its arm")
    rt.add_argument("idea_id")
    rt.add_argument("rating", choices=sorted(_RATINGS))
    rt.add_argument("--note", default="")
    rt.set_defaults(fn=cmd_rate)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.fn(args)
    except KeyboardInterrupt:
        print("\ninterrupted", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"error: {type(exc).__name__}: {exc}", file=sys.stderr)
        if "--debug" in (argv or sys.argv):
            raise
        return 1


if __name__ == "__main__":
    sys.exit(main())
