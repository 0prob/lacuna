"""Idea-generation operators.

An operator is a function `Seed -> Generation`. Every operator here is a
deterministic or LLM-assisted transformation with a declared input signature,
so the scheduler can treat operators as bandit arms and the meta-learner can
compare their payoff.

Two families:

  * `deterministic` — no LLM required. These run the ABC-bridge and
    contradiction-mining machinery over the concept graph directly, so the
    engine produces real candidates even with `llm.enabled == False`.
  * `llm_assisted` — wrap a deterministic seed in a structured prompt (TRIZ,
    conceptual blending, SCAMPER, abstraction laddering, ...) to turn a raw
    graph signal into a stated, checkable claim. These degrade to a no-op
    Generation with `error` set when no backend is available; the engine
    treats that as an ordinary empty pull, not a crash.

REGISTRY maps operator id -> callable(store, cfg, llm, seed) -> Generation.
Adding an operator means adding one function and one registry entry; nothing
else needs to know it exists.
"""

from __future__ import annotations

from typing import Callable

from ..types import Generation, Seed

OperatorFn = Callable[..., Generation]

REGISTRY: dict[str, OperatorFn] = {}
FAMILY: dict[str, str] = {}


def register(op_id: str, family: str):
    def deco(fn: OperatorFn) -> OperatorFn:
        REGISTRY[op_id] = fn
        FAMILY[op_id] = family
        return fn
    return deco


# Importing populates REGISTRY as a side effect.
from . import deterministic, llm_assisted  # noqa: E402,F401


def all_operators() -> list[str]:
    return sorted(REGISTRY)


def deterministic_operators() -> list[str]:
    return sorted(k for k, v in FAMILY.items() if v == "deterministic")


def run(op_id: str, store, cfg, llm, seed: Seed) -> Generation:
    fn = REGISTRY.get(op_id)
    if fn is None:
        return Generation(error=f"unknown operator {op_id!r}")
    try:
        return fn(store, cfg, llm, seed)
    except Exception as exc:  # an operator crashing must not crash the run
        return Generation(error=f"{type(exc).__name__}: {exc}")
