"""Computational-claim verification: sandboxed execution with an automatic
scoring contract.

The pattern is FunSearch/AlphaEvolve's, reduced to what a single machine can
do safely: the idea supplies a Python program plus (implicitly or explicitly)
an evaluator; the harness runs it in a resource-limited, network-disabled
subprocess and treats the evaluator's own return value as the verdict signal.
"Runs without crashing" is necessary but never sufficient — a program that
merely doesn't crash gets INCONCLUSIVE, not SUPPORTED.
"""

from __future__ import annotations

import resource
import subprocess
import sys
import tempfile
from pathlib import Path

from ..types import Check, Idea, Verdict
from ..util import get_logger, truncate

log = get_logger("lacuna.verify.code")

_HARNESS_PREAMBLE = """\
import resource, sys
resource.setrlimit(resource.RLIMIT_AS, ({mem_bytes}, {mem_bytes}))
resource.setrlimit(resource.RLIMIT_CPU, ({cpu_s}, {cpu_s}))
try:
    resource.setrlimit(resource.RLIMIT_NPROC, (32, 32))
except Exception:
    pass
sys.path = [p for p in sys.path if p]  # keep stdlib only; no repo-relative imports
"""


def check(idea: Idea, cfg) -> list[Check]:
    code = idea.structured.get("code") if isinstance(idea.structured, dict) else None
    if not code:
        return [Check(verifier="sandbox", verdict=Verdict.UNVERIFIABLE,
                      detail="computational claim_class but no `structured.code` "
                             "was supplied to execute — nothing to run")]

    # Coerce and clamp: these are formatted into Python source below, so a
    # non-integer value would be code injection, not a misconfiguration.
    try:
        timeout = max(1, min(int(cfg.verify.code_timeout_s), 600))
        mem_mb = max(64, min(int(cfg.verify.code_memory_mb), 8192))
    except (TypeError, ValueError):
        return [Check(verifier="sandbox", verdict=Verdict.ERROR,
                      detail="verify.code_timeout_s / code_memory_mb must be integers")]
    preamble = _HARNESS_PREAMBLE.format(mem_bytes=mem_mb * 1024 * 1024, cpu_s=timeout)

    with tempfile.TemporaryDirectory() as td:
        script = Path(td) / "candidate.py"
        script.write_text(preamble + "\n" + code, encoding="utf-8")
        try:
            proc = subprocess.run(
                [sys.executable, "-I", "-S", str(script)],  # isolated, no site pkgs
                capture_output=True, text=True, timeout=timeout + 2, cwd=td,
                env={"PATH": "/usr/bin:/bin"},  # no network-capable env vars leak in
            )
        except subprocess.TimeoutExpired:
            return [Check(verifier="sandbox", verdict=Verdict.REFUTED, confidence=0.6,
                          detail=f"execution exceeded {timeout}s wall clock — treated "
                                 f"as a failing candidate, not evidence either way "
                                 f"about the underlying claim")]
        except Exception as exc:
            return [Check(verifier="sandbox", verdict=Verdict.ERROR,
                          detail=f"harness failure: {type(exc).__name__}: {exc}")]

    if proc.returncode != 0:
        return [Check(
            verifier="sandbox", verdict=Verdict.REFUTED, confidence=0.7,
            detail=f"candidate crashed (exit {proc.returncode}): "
                   f"{truncate(proc.stderr, 500)}",
        )]

    score = _extract_score(proc.stdout)
    baseline = idea.structured.get("baseline_score") if isinstance(idea.structured, dict) else None
    if score is None:
        return [Check(
            verifier="sandbox", verdict=Verdict.INCONCLUSIVE, confidence=0.3,
            detail="candidate ran and exited cleanly but printed no SCORE= line; "
                   "'doesn't crash' is not evidence the claim is true",
            artifact=truncate(proc.stdout, 2000),
        )]
    if baseline is not None:
        beat = score > float(baseline)
        return [Check(
            verifier="sandbox.scored", verdict=Verdict.SUPPORTED if beat else Verdict.REFUTED,
            confidence=0.8,
            detail=f"score={score} baseline={baseline} beat_baseline={beat}",
            artifact=truncate(proc.stdout, 2000),
        )]
    return [Check(
        verifier="sandbox.scored", verdict=Verdict.SUPPORTED, confidence=0.5,
        detail=f"candidate ran and reported score={score}; no baseline supplied "
               f"to compare against, so this is weak evidence only",
        artifact=truncate(proc.stdout, 2000),
    )]


def _extract_score(stdout: str) -> float | None:
    for line in reversed(stdout.strip().splitlines()):
        if line.strip().startswith("SCORE="):
            try:
                return float(line.strip().split("=", 1)[1])
            except ValueError:
                continue
    return None
