"""Empirical-claim verification against the harvested corpus.

This is not novelty screening (see `novelty.py`) — novelty asks "has this
been said before"; this asks "does the corpus itself support or contradict
the specific claim". The distinction matters: a claim can be novel (nobody
stated it) while still being checkable against data already on hand (public
datasets, review-article consensus, meta-analysis conclusions harvested as
part of the corpus).

What this module can actually do without a full stats engine: find the
strongest matching documents, and use polarity cues (contains vs. rejects,
supports vs. no evidence for) already present in those abstracts as a weak
signal. This is deliberately conservative — it can raise or lower confidence,
it does not itself hand out SUPPORTED/REFUTED without at least the LLM panel
corroborating, because abstract-level polarity detection by regex is
unreliable enough that treating it as ground truth would be worse than saying
nothing.
"""

from __future__ import annotations

import re

from ..store import Store
from ..types import Check, Idea, Verdict
from ..util import get_logger, tokens

log = get_logger("lacuna.verify.corpus")

_NEGATION = re.compile(
    r"\b(no evidence|does not|did not|failed to|no significant|null result|"
    r"contrary to|refute[sd]?|disprove[sd]?|inconsistent with)\b", re.I)
_SUPPORT = re.compile(
    r"\b(confirm(?:s|ed)?|support[s]?|consistent with|demonstrate[sd]?|"
    r"validat(?:e|ed|es)|replicat(?:e|ed|es))\b", re.I)


def check(store: Store, idea: Idea, cfg) -> list[Check]:
    text = idea.text()
    key_terms = tokens(text, min_chars=4)[:12]
    if not key_terms:
        return [Check(verifier="corpus", verdict=Verdict.UNVERIFIABLE,
                      detail="no extractable key terms from the claim text")]

    hits = store.search_docs(" ".join(key_terms), limit=8)
    if not hits:
        return [Check(
            verifier="corpus", verdict=Verdict.INCONCLUSIVE, confidence=0.2,
            detail="no matching documents in the harvested corpus for this claim's "
                   "key terms — absence of a match here is weak evidence only; the "
                   "corpus is a small sample of the literature, not the literature "
                   "itself",
        )]

    support, oppose = 0, 0
    strongest = None
    for doc_id, score in hits[:5]:
        d = store.get_doc(doc_id)
        if not d:
            continue
        if strongest is None:
            strongest = d
        if _NEGATION.search(d.abstract):
            oppose += 1
        if _SUPPORT.search(d.abstract):
            support += 1

    if strongest is None:
        return [Check(
            verifier="corpus", verdict=Verdict.INCONCLUSIVE, confidence=0.2,
            detail="matching documents were not found in the local store",
        )]
    detail = (
        f"top corpus match: [{strongest.source}:{strongest.year}] "
        f"{strongest.title!r}. Of the top {min(5, len(hits))} matches, "
        f"{support} contain support-polarity language, {oppose} contain "
        f"negation/contradiction-polarity language. This is a weak lexical "
        f"signal, not a semantic verdict — treat as a lead for the LLM panel "
        f"or manual reading, not as ground truth."
    )
    if oppose > support:
        verdict, conf = Verdict.INCONCLUSIVE, 0.35
    elif support > 0:
        verdict, conf = Verdict.INCONCLUSIVE, 0.4
    else:
        verdict, conf = Verdict.INCONCLUSIVE, 0.25
    return [Check(verifier="corpus", verdict=verdict, confidence=conf, detail=detail,
                  artifact=strongest.id if strongest else "")]
