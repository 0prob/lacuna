"""Lacuna — a continually iterating discovery engine.

Lacuna generates candidate ideas, screens them against the documented literature,
tries hard to refute them, scores the survivors for value and actionability, and
learns which of its own methods actually work.

Design commitments (see docs/DESIGN.md):
  1. Nothing is trusted because a model said it. Every claim carries provenance
     and a verdict from a checker that could have said "refuted".
  2. Novelty is a graded, evidence-carrying quantity, never a boolean. "We did not
     find it" is recorded as exactly that, with the queries that were run.
  3. The engine produces value with zero LLM access. LLM backends amplify it.
  4. Every method the engine uses is an arm that must earn its allocation, measured
     against a retrospective backtest with known ground truth.
"""

__version__ = "0.2.0"
__all__ = ["__version__"]
