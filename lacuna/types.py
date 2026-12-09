"""The contracts every module codes against.

These dataclasses are the whole interface between the generator, the screener, the
verifiers, the scheduler and the reporter. If a module needs a field that is not
here, add it here first — the alternative is six modules with six private shapes.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass, field, asdict
from typing import Any

from .util import iso, new_id, sha


class ClaimClass(str, enum.Enum):
    """What kind of check is even possible for this claim.

    The routing rule for verifiers. Assigning this correctly is the single highest
    leverage decision in the pipeline: it determines whether an idea gets a real
    verdict or an opinion.
    """

    FORMAL = "formal"            # mathematical / logical: provable or refutable outright
    COMPUTATIONAL = "computational"  # implementable + benchmarkable against a baseline
    EMPIRICAL_PUBLIC = "empirical_public"  # testable against data we can download today
    EMPIRICAL_NEW = "empirical_new"  # needs a new experiment; only a protocol is producible
    PREDICTIVE = "predictive"    # a dated forecast that will resolve itself
    CONCEPTUAL = "conceptual"    # definitional/framing: only coherence + utility checks
    UNKNOWN = "unknown"

    @property
    def cheaply_checkable(self) -> bool:
        return self in (ClaimClass.FORMAL, ClaimClass.COMPUTATIONAL, ClaimClass.EMPIRICAL_PUBLIC)


class Verdict(str, enum.Enum):
    SUPPORTED = "supported"        # the check ran and the claim survived it
    REFUTED = "refuted"            # the check produced a concrete counterexample/contradiction
    INCONCLUSIVE = "inconclusive"  # the check ran and could not decide
    UNVERIFIABLE = "unverifiable"  # no check applies in this environment
    ERROR = "error"                # the checker itself failed

    @property
    def signal(self) -> float:
        """Reward contribution. Refutation is *informative*, so it is not the worst
        outcome — being uncheckable is."""
        return {
            Verdict.SUPPORTED: 1.0,
            Verdict.REFUTED: 0.15,
            Verdict.INCONCLUSIVE: 0.35,
            Verdict.UNVERIFIABLE: 0.05,
            Verdict.ERROR: 0.0,
        }[self]


class Status(str, enum.Enum):
    NEW = "new"                # generated, nothing done yet
    DUPLICATE = "duplicate"    # collapses into an existing idea
    SCREENED = "screened"      # novelty screen complete
    KNOWN = "known"            # prior art found; retained as evidence, not surfaced
    VERIFYING = "verifying"
    REFUTED = "refuted"
    SURVIVOR = "survivor"      # passed screening and at least one real check
    PROMOTED = "promoted"      # made it into a digest
    PARKED = "parked"          # interesting but blocked on something we cannot do


@dataclass(slots=True)
class Seed:
    """The input an operator transforms. Deliberately loose: different operators
    consume different slices of it, and the scheduler fills what it can."""

    domain: str = ""
    question: str = ""
    concepts: list[str] = field(default_factory=list)
    docs: list[str] = field(default_factory=list)      # doc ids grounding the seed
    payload: dict[str, Any] = field(default_factory=dict)  # operator-specific
    origin: str = ""                                   # how the seed was chosen

    def key(self) -> str:
        return sha(self.domain, self.question, "|".join(sorted(self.concepts)))


@dataclass(slots=True)
class NoveltyProbe:
    """One retrieval attempt made while looking for prior art. Stored so that a
    later run can tell the difference between 'nobody has done this' and 'we asked
    the wrong question in 2026'."""

    query: str
    source: str
    n_hits: int = 0
    top_sim: float = 0.0
    top_hits: list[dict] = field(default_factory=list)  # [{id,title,year,sim,url}]
    ran_at: str = field(default_factory=iso)
    error: str = ""
    stored: bool = False   # set by the store; prevents re-inserting evidence rows


@dataclass(slots=True)
class Novelty:
    """A graded novelty assessment with its own evidence attached.

    `score` is P(not already documented) as best we can estimate; `lo`/`hi` bracket
    it. A high score with two probes means much less than a high score with twelve
    across four sources, and the interval is what carries that distinction.
    """

    score: float = 0.5
    lo: float = 0.0
    hi: float = 1.0
    nearest: list[dict] = field(default_factory=list)  # closest prior art found
    probes: list[NoveltyProbe] = field(default_factory=list)
    sources_searched: list[str] = field(default_factory=list)
    verdict: str = "unscreened"   # unscreened|known|uncertain|no_prior_art_found
    note: str = ""

    @property
    def searched_well(self) -> bool:
        return len({p.source for p in self.probes}) >= 2 and len(self.probes) >= 4


@dataclass(slots=True)
class Check:
    """The result of one verifier running against one idea."""

    verifier: str
    verdict: Verdict = Verdict.UNVERIFIABLE
    confidence: float = 0.0
    detail: str = ""
    artifact: str = ""       # path to a script, proof, counterexample, dataset
    counterexample: str = ""
    seconds: float = 0.0
    ran_at: str = field(default_factory=iso)
    needs_llm: bool = False
    stored: bool = False   # set by the store; prevents re-inserting evidence rows

    def to_row(self) -> dict:
        d = asdict(self)
        d["verdict"] = self.verdict.value
        return d


@dataclass(slots=True)
class Valuation:
    """Why an idea is worth a human's attention, decomposed so it can be argued with."""

    value: float = 0.0           # importance if true
    actionability: float = 0.0   # can someone with a laptop move on it this week
    tractability: float = 0.0    # can it be settled at all
    neglectedness: float = 0.0
    horizon_days: int = 0        # estimated time to a first informative result
    elo: float = 1200.0
    rationale: str = ""
    next_action: str = ""        # the single concrete thing to do next
    falsifier: str = ""          # the single observation that would kill it


@dataclass(slots=True)
class Idea:
    """A candidate discovery, from generation through to digest."""

    id: str = field(default_factory=lambda: new_id("idea"))
    created_at: str = field(default_factory=iso)
    iteration: int = 0

    operator: str = ""
    variant: str = ""
    arm: str = ""
    domain: str = ""
    seed: Seed = field(default_factory=Seed)
    parents: list[str] = field(default_factory=list)

    title: str = ""
    statement: str = ""       # the claim, one falsifiable sentence
    rationale: str = ""       # why it might be true
    claim_class: ClaimClass = ClaimClass.UNKNOWN
    structured: dict[str, Any] = field(default_factory=dict)

    novelty: Novelty = field(default_factory=Novelty)
    checks: list[Check] = field(default_factory=list)
    valuation: Valuation = field(default_factory=Valuation)

    status: Status = Status.NEW
    score: float = 0.0
    cost_usd: float = 0.0
    tokens: int = 0
    tags: list[str] = field(default_factory=list)

    # ---- derived -----------------------------------------------------------

    def text(self) -> str:
        return f"{self.title}. {self.statement} {self.rationale}".strip()

    @property
    def best_verdict(self) -> Verdict:
        """The strongest thing any checker was able to say. Refutation dominates:
        one concrete counterexample outranks any amount of support."""
        if not self.checks:
            return Verdict.UNVERIFIABLE
        for v in (Verdict.REFUTED, Verdict.SUPPORTED, Verdict.INCONCLUSIVE,
                  Verdict.UNVERIFIABLE, Verdict.ERROR):
            if any(c.verdict is v for c in self.checks):
                return v
        return Verdict.UNVERIFIABLE

    @property
    def verification_strength(self) -> float:
        """0..1. Weighted by each checker's confidence, penalising the case where
        every check came from the same LLM (correlated blind spots do not add up)."""
        if not self.checks:
            return 0.0
        real = [c for c in self.checks if c.verdict is not Verdict.ERROR]
        if not real:
            return 0.0
        if any(c.verdict is Verdict.REFUTED for c in real):
            return 0.0
        deterministic = [c for c in real if not c.needs_llm]
        llm_only = [c for c in real if c.needs_llm]
        det_signal = sum(c.verdict.signal * max(c.confidence, 0.1) for c in deterministic)
        # An LLM panel of n saturates fast; treat it as sqrt(n) independent voices.
        llm_signal = 0.0
        if llm_only:
            avg = sum(c.verdict.signal * max(c.confidence, 0.1) for c in llm_only) / len(llm_only)
            llm_signal = avg * (len(llm_only) ** 0.5) * 0.5
        return min(1.0, det_signal / 2.0 + llm_signal / 2.0)

    def to_row(self) -> dict:
        return {
            "id": self.id,
            "created_at": self.created_at,
            "iteration": self.iteration,
            "operator": self.operator,
            "variant": self.variant,
            "arm": self.arm,
            "domain": self.domain,
            "title": self.title,
            "statement": self.statement,
            "rationale": self.rationale,
            "claim_class": self.claim_class.value,
            "status": self.status.value,
            "novelty": self.novelty.score,
            "novelty_lo": self.novelty.lo,
            "novelty_hi": self.novelty.hi,
            "novelty_verdict": self.novelty.verdict,
            "verification": self.verification_strength,
            "best_verdict": self.best_verdict.value,
            "value": self.valuation.value,
            "actionability": self.valuation.actionability,
            "elo": self.valuation.elo,
            "score": self.score,
            "cost_usd": self.cost_usd,
            "tokens": self.tokens,
            "fingerprint": "",  # filled by the store
            "simhash": 0,
            "structured": self.structured,
            "seed": asdict(self.seed),
            "parents": self.parents,
            "tags": self.tags,
        }


@dataclass(slots=True)
class Arm:
    """A scheduler arm: one (operator, domain) pairing whose payoff is being learned."""

    id: str
    operator: str
    domain: str
    pulls: int = 0
    reward_sum: float = 0.0
    reward_sq: float = 0.0
    alpha: float = 1.0
    beta: float = 4.0
    cost_sum: float = 0.0
    last_used: str = ""
    enabled: bool = True

    @property
    def mean(self) -> float:
        return self.reward_sum / self.pulls if self.pulls else 0.0

    @property
    def value_per_cost(self) -> float:
        return self.reward_sum / self.cost_sum if self.cost_sum > 0 else self.mean


@dataclass(slots=True)
class Doc:
    """A harvested literature record, normalised across sources."""

    id: str                       # "arxiv:2401.00001" / "openalex:W123" / "doi:10.x/y"
    source: str
    native_id: str
    title: str = ""
    abstract: str = ""
    year: int = 0
    published: str = ""
    authors: list[str] = field(default_factory=list)
    venue: str = ""
    doi: str = ""
    url: str = ""
    concepts: list[dict] = field(default_factory=list)  # [{"name":..., "score":...}]
    citations: int = 0
    raw: dict = field(default_factory=dict)

    def text(self) -> str:
        return f"{self.title}. {self.abstract}".strip()


@dataclass(slots=True)
class Generation:
    """What an operator hands back: candidates plus what it cost and what it saw."""

    ideas: list[Idea] = field(default_factory=list)
    cost_usd: float = 0.0
    tokens: int = 0
    llm_calls: int = 0
    note: str = ""
    error: str = ""
