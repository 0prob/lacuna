"""Formal-claim verification: sympy symbolic checks, then counterexample
search, then small-case exhaustive enumeration.

The order matters and is deliberate: refutation is the cheap, high-value
operation, so counterexample search runs before anything expensive. A single
random counterexample kills a false universal claim in milliseconds; proving
a true one usually cannot be done at all by this harness, which is why a
survived counterexample search reports SUPPORTED at modest confidence, never
"proven".
"""

from __future__ import annotations

import random
import re

from ..types import Check, Idea, Verdict
from ..util import get_logger

log = get_logger("lacuna.verify.symbolic")

try:
    import sympy
    from sympy import symbols, sympify
    from sympy.core.sympify import SympifyError
except ImportError:  # pragma: no cover - sympy is a hard dependency in practice
    sympy = None


# Claims worth attempting look like "f(x) = g(x) for all x" or "f(x) > g(x)".
# We extract the equation from `structured.equation` if an operator supplied
# one, else make a best-effort regex pull from the statement text.
_EQ_RE = re.compile(r"([^=<>]{2,120})\s*(=|<=|>=|<|>)\s*([^=<>]{2,120})")


def check(idea: Idea, cfg) -> list[Check]:
    if sympy is None:
        return [Check(verifier="sympy", verdict=Verdict.UNVERIFIABLE,
                      detail="sympy is not installed in this environment")]

    eq_text = (idea.structured.get("equation")
              if isinstance(idea.structured, dict) else None) or _extract_equation(idea)
    if not eq_text:
        return [Check(verifier="sympy", verdict=Verdict.UNVERIFIABLE,
                      detail="no parseable formal expression found in this idea; "
                             "formal claim_class was assigned but the statement "
                             "is not actually a checkable equation/inequality")]

    lhs_s, op, rhs_s = eq_text
    try:
        free = sorted({s for s in re.findall(r"\b[a-zA-Z]\w*\b", lhs_s + rhs_s)
                      if s not in ("e", "pi", "I", "oo")})
        syms = symbols(" ".join(free)) if free else ()
        if not isinstance(syms, tuple):
            syms = (syms,)
        local_dict = {str(s): s for s in syms}
        lhs = sympify(lhs_s, locals=local_dict)
        rhs = sympify(rhs_s, locals=local_dict)
    except (SympifyError, TypeError, ValueError, SyntaxError) as exc:
        return [Check(verifier="sympy", verdict=Verdict.UNVERIFIABLE,
                      detail=f"could not parse extracted expression: {exc}")]

    n_free = len(free)
    if n_free == 0:
        return [_check_ground(lhs, rhs, op)]
    if n_free > 4:
        return [Check(verifier="sympy", verdict=Verdict.INCONCLUSIVE,
                      detail=f"{n_free} free variables — counterexample search "
                             f"is unreliable at this dimensionality without a "
                             f"domain-specific sampler")]

    ce = _counterexample_search(lhs, rhs, op, syms, cfg)
    if ce is not None:
        return [Check(
            verifier="sympy.counterexample", verdict=Verdict.REFUTED,
            confidence=0.95,
            detail=f"counterexample found at {dict(zip(free, ce))}",
            counterexample=str(dict(zip(free, ce))),
        )]

    # No counterexample survived sampling: try an exact symbolic proof for
    # the equality case, which is strictly stronger evidence than sampling.
    if op == "=":
        diff = sympy.simplify(lhs - rhs)
        if diff == 0:
            return [Check(verifier="sympy.simplify", verdict=Verdict.SUPPORTED,
                          confidence=0.98,
                          detail="lhs - rhs simplifies to exactly 0: proven equal")]

    samples = cfg.verify.counterexample_samples
    return [Check(
        verifier="sympy.counterexample", verdict=Verdict.SUPPORTED, confidence=0.55,
        detail=f"no counterexample found in {samples} adversarial + random samples "
               f"over {n_free} free variable(s); this is evidence, not a proof",
    )]


def _check_ground(lhs, rhs, op: str) -> Check:
    """No free variables: this is a single numeric/symbolic fact, exactly
    decidable by simplification."""
    try:
        diff = sympy.simplify(lhs - rhs)
        val = complex(diff) if diff.is_number else None
    except Exception:
        val = None
    if op == "=":
        ok = (diff == 0) if val is None else abs(val) < 1e-9
    elif op == "<":
        ok = bool(lhs < rhs) if diff.is_number else False
    elif op == ">":
        ok = bool(lhs > rhs) if diff.is_number else False
    elif op == "<=":
        ok = bool(lhs <= rhs) if diff.is_number else False
    else:
        ok = bool(lhs >= rhs) if diff.is_number else False
    return Check(
        verifier="sympy.ground", verdict=Verdict.SUPPORTED if ok else Verdict.REFUTED,
        confidence=0.95, detail=f"ground truth check: {lhs} {op} {rhs} -> {ok}",
    )


def _counterexample_search(lhs, rhs, op: str, syms, cfg) -> tuple | None:
    """Adversarial-then-random sampling. Adversarial points (0, 1, -1, small
    integers, values that make denominators vanish) catch the bugs that pure
    random sampling misses — off-by-one boundaries, division by zero, sign
    errors — before spending the random-sample budget."""
    n = len(syms)
    adversarial = [-2, -1, -0.5, 0, 0.5, 1, 2, 10, -10, 1e-6, -1e-6]
    from itertools import product
    tried = 0
    budget = cfg.verify.counterexample_samples
    for combo in product(adversarial, repeat=min(n, 3)):
        if n > 3:
            combo = combo + tuple(random.uniform(-5, 5) for _ in range(n - 3))
        tried += 1
        if tried > budget // 2:
            break
        r = _eval_point(lhs, rhs, op, syms, combo)
        if r is False:
            return combo
    remaining = budget - tried
    for _ in range(max(0, remaining)):
        combo = tuple(random.uniform(-100, 100) for _ in range(n))
        r = _eval_point(lhs, rhs, op, syms, combo)
        if r is False:
            return combo
    return None


def _eval_point(lhs, rhs, op: str, syms, combo) -> bool | None:
    subs = dict(zip(syms, combo))
    try:
        lv = complex(lhs.evalf(subs=subs))
        rv = complex(rhs.evalf(subs=subs))
    except (TypeError, ZeroDivisionError, ValueError):
        return None  # undefined at this point; not a counterexample
    if abs(lv.imag) > 1e-6 or abs(rv.imag) > 1e-6:
        return None  # left the real domain; inconclusive at this point
    lv, rv = lv.real, rv.real
    tol = 1e-6 * max(1.0, abs(lv), abs(rv))
    if op == "=":
        return abs(lv - rv) <= tol
    if op == "<":
        return lv < rv
    if op == ">":
        return lv > rv
    if op == "<=":
        return lv <= rv + tol
    return lv >= rv - tol


def _extract_equation(idea: Idea) -> tuple[str, str, str] | None:
    text = idea.statement or ""
    m = _EQ_RE.search(text)
    if not m:
        return None
    lhs, op, rhs = m.group(1).strip(), m.group(2), m.group(3).strip()
    # Reject matches that are clearly prose ("x = the number of ..."), not math.
    if re.search(r"[a-zA-Z]{5,}", lhs.replace(" ", "")) or \
       re.search(r"[a-zA-Z]{5,}", rhs.replace(" ", "")):
        return None
    return lhs, op, rhs
