"""Where compute goes: a Thompson-sampling bandit over (operator, domain) arms,
plus a MAP-Elites archive that keeps the population spread across concept
space instead of collapsing onto whichever operator scored well first.

Two problems, two mechanisms:

  1. "Which arm to pull next" is a bandit problem with a sparse, noisy reward
     (most ideas are worthless) — Thompson sampling over a Beta posterior
     handles that well and needs no tuning beyond the prior, which is set
     pessimistic on purpose (`prior_beta=4` — expect failure until proven
     otherwise).
  2. "Don't let the archive collapse onto one theme" is a diversity problem a
     bandit alone cannot solve, because maximizing expected reward is exactly
     what produces mode collapse — the documented failure mode in every
     scaled idea-generation study this design draws on. MAP-Elites fixes it
     by keeping the best idea *per behavioral cell* rather than best overall,
     so a niche that is merely "pretty good" survives instead of being
     crowded out by a niche that is "very good".
"""

from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass

from .store import Store
from .types import Arm, ClaimClass, Idea
from .util import clamp, get_logger, softmax, to_signed64, wilson_interval

log = get_logger("lacuna.scheduler")


# ------------------------------------------------------------------- bandit


class Bandit:
    """Thompson sampling over Beta(alpha, beta) posteriors, one per arm.

    Reward is clamped to [0, 1] and treated as a Bernoulli-ish signal even
    though it is really continuous (see `reward.py`); Beta-Bernoulli is the
    standard, well-behaved approximation and its posterior mean is exactly
    the arm's observed win rate, which makes `arm.mean` interpretable on its
    own without touching the sampler.
    """

    def __init__(self, store: Store, cfg):
        self.store = store
        self.cfg = cfg

    def ensure_arms(self, operators: list[str], domains: list[str]) -> list[Arm]:
        arms = []
        for op in operators:
            for dom in (domains or [""]):
                arm = self.store.ensure_arm(op, dom)
                if arm.pulls == 0:
                    arm.alpha = self.cfg.scheduler.prior_alpha
                    arm.beta = self.cfg.scheduler.prior_beta
                    self.store.update_arm(arm)
                arms.append(arm)
        return arms

    def select(self, arms: list[Arm], n: int) -> list[Arm]:
        """Pick n arms (with replacement) to pull this iteration."""
        enabled = [a for a in arms if a.enabled]
        if not enabled:
            return []
        algo = self.cfg.scheduler.algorithm
        floor = self.cfg.scheduler.explore_floor
        picks: list[Arm] = []
        for _ in range(n):
            if random.random() < floor:
                picks.append(random.choice(enabled))
                continue
            if algo == "ucb1":
                picks.append(self._ucb1(enabled))
            elif algo == "exp3":
                picks.append(self._exp3(enabled))
            else:
                picks.append(self._thompson(enabled))
        return picks

    def _thompson(self, arms: list[Arm]) -> Arm:
        samples = [(random.betavariate(max(1e-3, a.alpha), max(1e-3, a.beta)), a)
                  for a in arms]
        return max(samples, key=lambda t: t[0])[1]

    def _ucb1(self, arms: list[Arm]) -> Arm:
        total = sum(a.pulls for a in arms) + 1
        def score(a: Arm) -> float:
            if a.pulls == 0:
                return float("inf")
            return a.mean + math.sqrt(2 * math.log(total) / a.pulls)
        return max(arms, key=score)

    def _exp3(self, arms: list[Arm], gamma: float = 0.1) -> Arm:
        weights = [math.exp(clamp(a.mean, -10, 10)) for a in arms]
        probs = softmax(weights, temperature=1.0)
        probs = [(1 - gamma) * p + gamma / len(arms) for p in probs]
        r = random.random()
        acc = 0.0
        for arm, p in zip(arms, probs):
            acc += p
            if r <= acc:
                return arm
        return arms[-1]

    def update(self, arm: Arm, reward: float, cost: float, iteration: int,
              idea_id: str | None = None, **detail) -> None:
        reward = clamp(reward)
        disc = self.cfg.scheduler.discount
        # Sliding relevance: the world drifts (a domain gets picked over, an
        # operator's prompt changes), so old evidence is discounted rather
        # than treated as permanently as fresh evidence.
        arm.alpha = arm.alpha * disc + reward
        arm.beta = arm.beta * disc + (1 - reward)
        arm.pulls += 1
        arm.reward_sum += reward
        arm.reward_sq += reward * reward
        arm.cost_sum += cost
        self.store.update_arm(arm)
        self.store.record_trial(arm.id, idea_id, reward, cost, iteration, **detail)

    def prune(self) -> list[str]:
        """Disable arms with enough evidence of being reliably bad. Pruned
        arms stay in the table (so their history survives) but stop being
        selected — the explore floor still occasionally revisits them, since
        an operator that is bad in general can still be good in one niche
        the sampling hasn't found yet."""
        disabled = []
        min_pulls = self.cfg.scheduler.min_pulls_before_prune
        for arm in self.store.arms(enabled_only=True):
            if arm.pulls < min_pulls:
                continue
            lo, _ = wilson_interval(int(arm.reward_sum), arm.pulls)
            if lo < 0.02 and arm.mean < 0.05:
                arm.enabled = False
                self.store.update_arm(arm)
                disabled.append(arm.id)
        return disabled

    def report(self) -> list[dict]:
        arms = sorted(self.store.arms(enabled_only=False), key=lambda a: -a.mean)
        return [
            {"arm": a.id, "operator": a.operator, "domain": a.domain,
             "pulls": a.pulls, "mean": round(a.mean, 4),
             "value_per_cost": round(a.value_per_cost, 4),
             "cost_sum": round(a.cost_sum, 4), "enabled": a.enabled}
            for a in arms
        ]


# --------------------------------------------------------------- reward


def compute_reward(idea: Idea) -> float:
    """Turn a fully-screened idea into a scalar reward for the arm that
    produced it.

    Weighted combination of novelty, verification strength, and value —
    duplicates and refuted ideas score near zero regardless of how "creative"
    they looked, which is what keeps the bandit honest: an operator that
    produces plausible-sounding but false or unoriginal output must not look
    good just because it's prolific.
    """
    if idea.status.value in ("duplicate", "known"):
        return 0.02
    if idea.best_verdict.value == "refuted":
        return 0.05
    w = {"novelty": 0.3, "verification": 0.35, "value": 0.35}
    return clamp(
        w["novelty"] * idea.novelty.score
        + w["verification"] * idea.verification_strength
        + w["value"] * idea.valuation.value
    )


# --------------------------------------------------------- MAP-Elites archive


def descriptor(idea: Idea, cfg) -> dict:
    """The behavioral descriptor that defines an idea's cell. Deliberately
    orthogonal to reward: domain and claim class describe WHAT the idea is
    about, novelty-bin describes HOW UNEXPECTED it is, horizon describes HOW
    FAST it could be checked — none of these correlate strongly with "is it
    good", which is the property that makes the archive resist collapsing
    onto one high-scoring theme.
    """
    bins = max(1, cfg.archive.novelty_bins)
    nb = max(0, min(bins - 1, int(idea.novelty.score * bins)))
    horizon = "fast" if idea.valuation.horizon_days <= 7 else \
        "medium" if idea.valuation.horizon_days <= 60 else "slow"
    return {
        "domain": idea.domain or "general",
        "claim_class": idea.claim_class.value,
        "novelty_bin": nb,
        "horizon": horizon,
    }


def cell_key(idea: Idea, cfg) -> str:
    d = descriptor(idea, cfg)
    fields = cfg.archive.descriptor
    return "|".join(str(d.get(f, "")) for f in fields)


def update_archive(store: Store, idea: Idea, cfg) -> bool:
    """Insert into the MAP-Elites archive if the idea beats the weakest
    occupant of its cell (or the cell has room). Returns True if inserted."""
    cell = cell_key(idea, cfg)
    fitness = idea.score
    max_per_cell = cfg.archive.max_per_cell
    rows = store.conn.execute(
        "SELECT slot, idea_id, fitness FROM elite WHERE cell=? ORDER BY fitness ASC",
        (cell,),
    ).fetchall()
    existing = next(((s, f) for s, iid, f in rows if iid == idea.id), None)
    if existing is not None:
        slot, prev_fit = existing
        if fitness <= prev_fit:
            return False
    elif len(rows) < max_per_cell:
        slot = len(rows)
    else:
        weakest_slot, weakest_idea, weakest_fit = rows[0]
        if fitness <= weakest_fit:
            return False
        slot = weakest_slot
    from .util import iso
    store.conn.execute(
        "INSERT INTO elite(cell,slot,idea_id,fitness,descriptor,updated_at) "
        "VALUES(?,?,?,?,?,?) ON CONFLICT(cell,slot) DO UPDATE SET "
        "idea_id=excluded.idea_id, fitness=excluded.fitness, "
        "descriptor=excluded.descriptor, updated_at=excluded.updated_at",
        (cell, slot, idea.id, fitness, json.dumps(descriptor(idea, cfg)), iso()),
    )
    return True


def archive_coverage(store: Store) -> dict:
    rows = store.conn.execute(
        "SELECT COUNT(DISTINCT cell), COUNT(*), AVG(fitness), MAX(fitness) FROM elite"
    ).fetchone()
    return {"occupied_cells": rows[0] or 0, "elites": rows[1] or 0,
            "mean_fitness": round(rows[2] or 0.0, 4), "best_fitness": round(rows[3] or 0.0, 4)}
