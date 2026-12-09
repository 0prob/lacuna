"""The iteration loop: pick an arm, generate, dedup, screen, verify, value,
learn, repeat.

Every stage is a cheap-abort gate before the next, expensive one:

  generate -> dedup (near-free) -> novelty screen (network, cheap) ->
  verify (can be expensive: sandboxed execution, LLM panel) -> valuation
  (cheap) -> archive + reward the arm that produced it

A duplicate never reaches novelty screening. A known-documented idea never
reaches the LLM judge panel. Nothing here assumes an LLM is present — every
stage degrades to its deterministic behavior when `llm.enabled` is False, and
the loop still produces ranked, archived, reward-generating output.

One iteration is one call to `Engine.step()`. The CLI's `run` command calls it
in a loop with a wall-clock and iteration-count budget; a cron job can call it
once per invocation and rely on the store for continuity — there is no
in-memory state that does not survive a restart.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from . import operators as ops
from . import scheduler as sched
from . import valuation as val
from . import verify as verify_mod
from .corpus import Corpus
from .graph import index_new_docs
from .llm import LLM, LLMUnavailable, cosine, get_embedder, get_llm
from .novelty import screen as screen_novelty
from .operators.llm_assisted import refine as refine_idea
from .store import Store
from .types import Idea, Seed, Status
from .util import Timer, get_logger, iso

log = get_logger("lacuna.engine")


@dataclass(slots=True)
class IterationResult:
    iteration: int
    arm: str = ""
    operator: str = ""
    domain: str = ""
    generated: int = 0
    duplicates: int = 0
    screened: int = 0
    survivors: int = 0
    promoted: int = 0
    cost_usd: float = 0.0
    tokens: int = 0
    seconds: float = 0.0
    note: str = ""


class Engine:
    def __init__(self, cfg, store: Store | None = None, llm: LLM | None = None):
        self.cfg = cfg
        self._owns_store = store is None
        self.store = store or Store(cfg.paths.db)
        self.llm = llm or get_llm(cfg, self.store)
        self.corpus = Corpus(cfg, self.store)
        self.bandit = sched.Bandit(self.store, cfg)
        self.embedder = get_embedder(cfg)
        self.iteration = int(self.store.get_meta("iteration", 0) or 0)

    def close(self) -> None:
        self.corpus.close()
        if self._owns_store:
            self.store.close()

    def __enter__(self) -> "Engine":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # ------------------------------------------------------------- domains

    def domains(self) -> list[str]:
        configured = list(self.cfg.generate.domains or [])
        if configured:
            return configured
        rows = self.store.conn.execute(
            "SELECT DISTINCT domain FROM idea WHERE domain<>'' LIMIT 50"
        ).fetchall()
        found = [r[0] for r in rows]
        return found or [""]

    def operator_ids(self) -> list[str]:
        configured = list(self.cfg.generate.operators or [])
        if configured:
            return configured
        pool = ops.deterministic_operators()
        if self.llm.enabled:
            pool += [op for op in ops.all_operators() if op not in pool]
        return pool

    # ---------------------------------------------------------------- step

    def step(self, iteration: int | None = None, *, domains: list[str] | None = None,
             operators: list[str] | None = None) -> IterationResult:
        it = iteration if iteration is not None else self.iteration
        result = IterationResult(iteration=it)
        with Timer() as total:
            doms = domains if domains else self.domains()
            ops_pool = operators if operators else self.operator_ids()
            arms = self.bandit.ensure_arms(ops_pool, doms)
            picks = self.bandit.select(arms, 1)
            if not picks:
                result.note = "no enabled arms"
                return result
            arm = picks[0]
            result.arm, result.operator, result.domain = arm.id, arm.operator, arm.domain

            seed = self._make_seed(arm.domain)
            gen = ops.run(arm.operator, self.store, self.cfg, self.llm, seed)
            result.generated = len(gen.ideas)
            result.cost_usd += gen.cost_usd
            result.tokens += gen.tokens
            if gen.error:
                result.note = gen.error

            survivors: list[Idea] = []
            for idea in gen.ideas:
                idea.iteration = it
                idea.arm = arm.id
                self._pipeline(idea, result)
                if idea.status not in (Status.DUPLICATE, Status.KNOWN, Status.PARKED):
                    survivors.append(idea)

            if survivors:
                try:
                    anchors = self.store.top_elites(
                        limit=4, exclude_ids={i.id for i in survivors}
                    )
                    val.run_tournament(self.store, self.llm, self.cfg, survivors + anchors)
                except Exception as exc:
                    # Pairwise ranking is a refinement, not load-bearing — a
                    # tournament failure must never cost the run its scores.
                    log.warning("tournament failed, scoring without it: %s", exc)
                for idea in survivors:
                    idea.score = self._final_score(idea)
                    sched.update_archive(self.store, idea, self.cfg)
                    self.store.put_idea(idea)  # persist post-tournament score/elo
                if getattr(self, "_active_harvest", False) or self.cfg.generate.get("active_harvest", False):
                    self._active_harvest_for(survivors)

            # Reward the arm from the best survivor this pull produced (an
            # operator that occasionally produces one great idea among five
            # duds should not be scored as if every pull were the dud).
            reward = max((sched.compute_reward(i) for i in gen.ideas), default=0.0)
            self.bandit.update(arm, reward, result.cost_usd, it,
                              idea_id=survivors[0].id if survivors else None)

            result.survivors = len(survivors)
            result.promoted = sum(1 for i in survivors if i.status == Status.SURVIVOR)

        result.seconds = total.seconds
        self.store.event("iteration", ref=arm.id, **{
            "generated": result.generated, "survivors": result.survivors,
            "cost_usd": round(result.cost_usd, 5),
        })
        self.iteration = it + 1
        self.store.set_meta("iteration", self.iteration)
        return result

    def _make_seed(self, domain: str) -> Seed:
        from .graph import domain_terms
        concepts: list[str] = []
        if domain:
            keywords = [domain] + [w for w in domain.split() if len(w) >= 4 and w.lower() != domain.lower()]
            ids = domain_terms(self.store, keywords, limit=5)
            names = self.store.term_names(ids)
            concepts = list(names.values())
        return Seed(domain=domain, question=domain, concepts=concepts, origin="scheduler")

    # ------------------------------------------------------------ pipeline

    def _pipeline(self, idea: Idea, result: IterationResult) -> None:
        # 1. Dedup — cheapest possible gate, runs before any network call.
        near = self.store.find_similar_ideas(idea, max_hamming=6, limit=1)
        if not near and self.embedder.is_semantic:
            recent = self.store.ideas(order="created_at DESC", limit=60)
            if recent:
                v_new = self.embedder.embed_one(idea.text())
                vecs = self.embedder.embed([r.text() for r in recent])
                thresh = float(self.cfg.generate.dedup_sim)
                for r, v_old in zip(recent, vecs):
                    if r.id != idea.id and cosine(v_new, v_old) >= thresh:
                        near = [(r.id, 0)]
                        break
        if near:
            idea.status = Status.DUPLICATE
            idea.tags.append(f"dup_of:{near[0][0]}")
            result.duplicates += 1
            self.store.put_idea(idea)
            return

        # 2. Novelty screen.
        # Screening runs before any LLM refinement on purpose: it is cheap,
        # and most candidates die here, so refining first would pay model
        # cost on ideas about to be discarded. Deterministic ideas screen on
        # their declared subject terms, which refinement does not change.
        cost_before = idea.cost_usd
        tokens_before = idea.tokens
        idea.novelty = screen_novelty(self.store, self.corpus, self.llm, idea, self.cfg)
        result.screened += 1
        if idea.novelty.verdict == "known":
            idea.status = Status.KNOWN
            result.cost_usd += idea.cost_usd - cost_before
            result.tokens += idea.tokens - tokens_before
            self.store.put_idea(idea)
            return
        idea.status = Status.SCREENED

        # 3. Optional refinement of templated (deterministic-operator) ideas.
        if self.cfg.llm.get("refine_deterministic", True) and "llm" not in idea.tags:
            refine_idea(self.store, self.cfg, self.llm, idea)
            if "judged_vacuous" in idea.tags:
                idea.status = Status.PARKED
                result.cost_usd += idea.cost_usd - cost_before
                result.tokens += idea.tokens - tokens_before
                self.store.put_idea(idea)
                return

        # 4. Verify.
        idea.status = Status.VERIFYING
        idea.checks = verify_mod.verify(self.store, self.cfg, self.llm, idea)

        # 5. Valuation (heuristic pass always; tournament happens per-iteration).
        val.heuristic_value(idea)

        idea.status = Status.REFUTED if idea.best_verdict.value == "refuted" else Status.SURVIVOR
        result.cost_usd += idea.cost_usd - cost_before
        result.tokens += idea.tokens - tokens_before
        self.store.put_idea(idea)

    def _final_score(self, idea: Idea) -> float:
        w = self.cfg.valuation.weights
        elo_norm = (idea.valuation.elo - 1000.0) / 800.0  # ~[0,1] over a plausible Elo band
        return max(0.0, min(1.0,
            w.novelty * idea.novelty.score
            + w.verification * idea.verification_strength
            + w.value * idea.valuation.value
            + w.actionability * idea.valuation.actionability
        )) * 0.85 + max(0.0, min(1.0, elo_norm)) * 0.15

    # ---------------------------------------------------------------- run

    def _active_harvest_for(self, survivors: list[Idea], max_queries: int = 2) -> None:
        queries: list[str] = []
        for idea in sorted(survivors, key=lambda i: -i.score):
            qt = (idea.structured or {}).get("query_terms") if isinstance(idea.structured, dict) else None
            if qt and len(qt) >= 2:
                queries.append(f"{qt[0]} {qt[1]}")
            if len(queries) >= max_queries:
                break
        if queries:
            try:
                self.harvest(queries, per_query=10)
            except Exception as exc:
                log.warning("active harvest failed: %s", exc)

    def run(self, *, iterations: int | None = None, seconds: float | None = None,
            on_step=None, active_harvest: bool = False,
            domains: list[str] | None = None,
            operators: list[str] | None = None) -> list[IterationResult]:
        """Iterate until either budget is exhausted. Both budgets optional;
        at least one should be set by the caller or this runs forever."""
        self._active_harvest = active_harvest
        results = []
        deadline = time.monotonic() + seconds if seconds else None
        n = 0
        while True:
            if iterations is not None and n >= iterations:
                break
            if deadline is not None and time.monotonic() >= deadline:
                break
            blocked, why = self.llm.budget_exhausted()
            if blocked:
                log.info("budget exhausted mid-run: %s", why)
                break
            r = self.step(domains=domains, operators=operators)
            results.append(r)
            if on_step:
                on_step(r)
            n += 1
            if r.note == "no enabled arms":
                break
        self.bandit.prune()
        return results

    # ------------------------------------------------------------- harvest

    def harvest(self, queries: list[str], sources: list[str] | None = None,
               per_query: int = 100, year_min: int | None = None,
               year_max: int | None = None) -> dict:
        stats = self.corpus.harvest(queries, sources=sources, per_query=per_query,
                                    year_min=year_min, year_max=year_max)
        indexed = index_new_docs(self.store, self.cfg)
        stats["indexed"] = indexed
        return stats
