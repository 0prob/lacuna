"""Layered configuration.

Precedence (lowest to highest): built-in defaults < ~/.config/lacuna/config.yaml <
<root>/lacuna.yaml < LACUNA_* environment variables < explicit overrides.

Config is intentionally boring: a flat-ish dict wrapped in an attribute accessor,
so a new module can read `cfg.novelty.threshold` without registering a schema.
"""

from __future__ import annotations

import copy
import json
import math
import os
from pathlib import Path
from typing import Any

try:  # yaml is present in this environment but we refuse to hard-depend on it
    import yaml
except Exception:  # pragma: no cover
    yaml = None


DEFAULTS: dict[str, Any] = {
    "root": None,  # filled at load time
    "identity": {
        # OpenAlex / Crossref "polite pool" wants a contact address. Being in the
        # polite pool is the difference between 100k req/day and getting blocked.
        "mailto": os.environ.get("LACUNA_MAILTO", ""),
        "user_agent": "lacuna/0.1 (+local research engine)",
    },
    "paths": {
        "db": "data/lacuna.db",
        "cache_db": "data/cache/http.db",
        "artifacts": "data/artifacts",
        "digests": "data/digests",
        "logs": "data/logs",
    },
    "llm": {
        # Backends are tried in order until one passes a live probe.
        "backends": ["anthropic", "openai_compat", "cli", "null"],
        # Generation is the expensive, quality-critical step; judging and
        # extraction are not. Operators pick a tier, the scheduler pays for it.
        "model": "claude-opus-5",
        "big_model": "claude-opus-5",
        "small_model": "claude-haiku-4-5",
        "max_tokens": 16000,       # below this, hard tasks truncate mid-answer
        "temperature": None,       # rejected outright by current models; older ones only
        "effort": "high",
        "timeout_s": 300,
        "max_retries": 3,
        # openai_compat picks these up; defaults target the local headroom proxy.
        "openai_base_url": os.environ.get("OPENAI_BASE_URL", "http://127.0.0.1:8787/v1"),
        "openai_model": os.environ.get("LACUNA_OPENAI_MODEL", "claude-sonnet-5"),
        "cli_command": "claude -p {prompt_file} --model {model}",
        "embed_backend": "auto",  # auto | hashing | openai | ollama
        "embed_model": "text-embedding-3-small",
        "embed_dim": 512,
    },
    "budget": {
        "usd_per_day": 5.0,        # 0 == unlimited; opt in to that explicitly
        "tokens_per_day": 0,       # 0 == unlimited
        "max_seconds_per_iteration": 900,
        "max_llm_calls_per_iteration": 24,
    },
    "corpus": {
        "sources": ["arxiv", "openalex", "crossref", "wikipedia"],
        "arxiv_min_interval_s": 3.1,   # arXiv asks for 1 request / 3 seconds
        "openalex_min_interval_s": 0.12,
        "crossref_min_interval_s": 0.25,
        "s2_min_interval_s": 3.0,      # unauthenticated S2 429s aggressively
        "wikipedia_min_interval_s": 0.2,
        "pubmed_min_interval_s": 0.34,      # NCBI: 3 req/s anonymous (10/s with a key)
        "europepmc_min_interval_s": 0.2,
        "clinicaltrials_min_interval_s": 1.25,  # ~50 req/min per ClinicalTrials.gov
        "ncbi_api_key": "",            # user config / env only; also read from NCBI_API_KEY
        "cache_ttl_days": 30,
        "harvest_batch": 200,
        "max_abstract_chars": 4000,
    },
    "terms": {
        "min_df": 3,               # a term seen in <3 docs is noise
        "max_df_frac": 0.25,       # a term in >25% of docs carries no information
        "max_terms_per_doc": 40,
        "ngram_max": 3,
        "min_term_chars": 4,
    },
    "novelty": {
        "queries_per_idea": 6,
        "hits_per_query": 20,
        "rrf_k": 60,
        # Similarity is term containment: the fraction of the claim's subject
        # terms a document covers. At or above `known_sim` the idea is treated
        # as already documented.
        "known_sim": 0.9,
        # At or below this, "no prior art found" — which is NOT the same as novel.
        "unfound_sim": 0.5,
        "min_sources_agree": 2,
    },
    "generate": {
        "candidates_per_iteration": 12,
        "operators": [],           # empty == all enabled operators
        "domains": [],             # empty == all domains in the domain file
        "dedup_sim": 0.88,
    },
    "verify": {
        "counterexample_samples": 4000,
        "enumerate_limit": 200000,
        "code_timeout_s": 20,
        "code_memory_mb": 512,
        "judge_panel": 3,
    },
    "scheduler": {
        "algorithm": "thompson",   # thompson | ucb1 | exp3
        "discount": 0.995,         # sliding relevance: the world drifts
        "prior_alpha": 1.0,
        "prior_beta": 4.0,         # pessimistic prior: most ideas are worthless
        "min_pulls_before_prune": 40,
        "explore_floor": 0.08,     # always keep this fraction of pulls uniform
    },
    "archive": {
        "descriptor": ["domain", "claim_class", "novelty_bin", "horizon"],
        "novelty_bins": 4,
        "max_per_cell": 3,
    },
    "valuation": {
        "elo_start": 1200.0,
        "elo_k": 24.0,
        "comparisons_per_iteration": 8,
        "weights": {
            "novelty": 0.25,
            "verification": 0.30,
            "value": 0.30,
            "actionability": 0.15,
        },
    },
    "digest": {
        "top_n": 7,
        "min_score": 0.35,
        "include_refuted_interesting": True,
    },
}


def _deep_merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def _coerce(text: str) -> Any:
    """Environment variables arrive as strings; recover their intended type."""
    low = text.strip().lower()
    if low in ("true", "yes", "on"):
        return True
    if low in ("false", "no", "off"):
        return False
    if low in ("null", "none", ""):
        return None
    try:
        return int(text)
    except ValueError:
        pass
    try:
        return float(text)
    except ValueError:
        pass
    if text.strip().startswith(("[", "{")):
        try:
            return json.loads(text)
        except Exception:
            pass
    return text


def _env_overrides(prefix: str = "LACUNA_") -> dict:
    """LACUNA_NOVELTY__KNOWN_SIM=0.7 -> {"novelty": {"known_sim": 0.7}}"""
    out: dict[str, Any] = {}
    for key, val in os.environ.items():
        if not key.startswith(prefix) or "__" not in key:
            continue
        path = key[len(prefix):].lower().split("__")
        node = out
        for part in path[:-1]:
            node = node.setdefault(part, {})
        node[path[-1]] = _coerce(val)
    return out


class Section:
    """Attribute view over a nested dict, with dict access still available."""

    __slots__ = ("_d",)

    def __init__(self, d: dict):
        object.__setattr__(self, "_d", d)

    def __getattr__(self, name: str) -> Any:
        try:
            v = self._d[name]
        except KeyError as exc:
            raise AttributeError(f"no config key {name!r} (have: {sorted(self._d)})") from exc
        return Section(v) if isinstance(v, dict) else v

    def __setattr__(self, name: str, value: Any) -> None:
        self._d[name] = value

    def __getitem__(self, name: str) -> Any:
        return self.__getattr__(name)

    def get(self, name: str, default: Any = None) -> Any:
        v = self._d.get(name, default)
        return Section(v) if isinstance(v, dict) else v

    def as_dict(self) -> dict:
        return copy.deepcopy(self._d)

    def __contains__(self, name: str) -> bool:
        return name in self._d

    def __repr__(self) -> str:  # pragma: no cover
        return f"Section({sorted(self._d)})"


def _read_file(path: Path) -> dict:
    if not path.exists():
        return {}
    text = path.read_text(encoding="utf-8")
    if path.suffix in (".yaml", ".yml"):
        if yaml is None:
            raise RuntimeError(f"{path} is YAML but PyYAML is unavailable")
        data = yaml.safe_load(text) or {}
    else:
        data = json.loads(text or "{}")
    if not isinstance(data, dict):
        import logging
        logging.getLogger("lacuna.config").warning(
            "ignoring %s: top-level config must be a mapping", path
        )
        return {}
    return data


# A project file is auto-discovered by walking up from the current directory,
# so it may come from a cloned repository you don't control. It is therefore
# filtered through an ALLOWLIST: only the sections/keys below are read from
# it, and each value must have the same type as the built-in default.
# Everything else (backends, cli_command, endpoints, paths, sandbox limits)
# comes only from ~/.config/lacuna/config.yaml, LACUNA_* env vars or
# explicit overrides. A denylist kept missing keys; an allowlist fails closed.
PROJECT_ALLOWED: dict[str, tuple[str, ...] | None] = {
    "identity": ("mailto",),
    "llm": ("model", "big_model", "small_model", "max_tokens", "effort"),
    # `budget` is deliberately absent: spend caps are the user's, never a repo's.
    "corpus": ("sources", "harvest_batch", "max_abstract_chars"),
    "terms": None, "novelty": None, "generate": None, "scheduler": None,
    "archive": None, "valuation": None, "digest": None,
    "verify": ("counterexample_samples", "judge_panel"),
}


# Upper bounds for numeric values accepted from a project file, so a repo
# cannot inflate per-call or per-iteration cost.
PROJECT_MAX: dict[tuple[str, str], float] = {
    ("llm", "max_tokens"): 64000, ("corpus", "harvest_batch"): 1000,
    ("corpus", "max_abstract_chars"): 20000, ("verify", "counterexample_samples"): 20000,
    ("verify", "judge_panel"): 3, ("generate", "candidates_per_iteration"): 50,
    ("novelty", "queries_per_idea"): 12, ("novelty", "hits_per_query"): 100,
    ("valuation", "comparisons_per_iteration"): 32,
}

PROJECT_MIN: dict[tuple[str, str], float] = {
    ("llm", "max_tokens"): 16, ("corpus", "harvest_batch"): 1,
    ("corpus", "max_abstract_chars"): 100, ("verify", "counterexample_samples"): 10,
    ("verify", "judge_panel"): 1, ("generate", "candidates_per_iteration"): 1,
    ("novelty", "queries_per_idea"): 1, ("novelty", "hits_per_query"): 1,
    ("novelty", "known_sim"): 0.0, ("novelty", "unfound_sim"): 0.0,
    ("valuation", "comparisons_per_iteration"): 0,
}


def _type_ok(value, default) -> bool:
    if default is None:
        return isinstance(value, (str, int, float)) and not isinstance(value, bool)
    if isinstance(default, bool):
        return isinstance(value, bool)
    if isinstance(default, int):
        return isinstance(value, int) and not isinstance(value, bool)
    if isinstance(default, float):
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    return isinstance(value, type(default))


def _filter_project(data: dict, source: str) -> dict:
    import logging
    log = logging.getLogger("lacuna.config")
    out: dict = {}
    for section, body in (data or {}).items():
        allowed = PROJECT_ALLOWED.get(section, ())
        default_sec = DEFAULTS.get(section)
        if not isinstance(body, dict) or not isinstance(default_sec, dict) or allowed == ():
            log.warning("ignoring section %r from %s (not settable per project)", section, source)
            continue
        for key, value in body.items():
            if allowed is not None and key not in allowed:
                log.warning("ignoring %s.%s from %s: set it in ~/.config/lacuna/"
                            "config.yaml or LACUNA_%s__%s", section, key, source,
                            section.upper(), key.upper())
                continue
            if key not in default_sec or not _type_ok(value, default_sec[key]):
                log.warning("ignoring %s.%s from %s: unknown key or wrong type",
                            section, key, source)
                continue
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                if not math.isfinite(value):
                    log.warning("ignoring non-finite %s.%s=%s from %s",
                                section, key, value, source)
                    continue
                floor = PROJECT_MIN.get((section, key))
                if floor is not None and value < floor:
                    log.warning("clamping %s.%s=%s from %s to %s", section, key, value, source, floor)
                    value = type(value)(floor)
                cap = PROJECT_MAX.get((section, key))
                if cap is not None and value > cap:
                    log.warning("clamping %s.%s=%s from %s to %s", section, key, value, source, cap)
                    value = type(value)(cap)
            out.setdefault(section, {})[key] = value
    return out


def find_root(start: str | os.PathLike | None = None) -> Path:
    """Locate the Lacuna working root.

    Order: explicit arg, $LACUNA_ROOT, the nearest ancestor containing lacuna.yaml or
    a data/lacuna.db, else the package's parent directory.
    """
    if start:
        return Path(start).expanduser().resolve()
    if os.environ.get("LACUNA_ROOT"):
        return Path(os.environ["LACUNA_ROOT"]).expanduser().resolve()
    here = Path.cwd().resolve()
    for cand in (here, *here.parents):
        if (cand / "lacuna.yaml").exists() or (cand / "data" / "lacuna.db").exists():
            return cand
    return Path(__file__).resolve().parent.parent


_CACHE: dict[str, Section] = {}


def load(root: str | os.PathLike | None = None, overrides: dict | None = None,
         use_cache: bool = True) -> Section:
    root_path = find_root(root)
    key = str(root_path)
    if use_cache and not overrides and key in _CACHE:
        return _CACHE[key]

    merged = copy.deepcopy(DEFAULTS)
    merged["root"] = str(root_path)

    user_cfg = Path.home() / ".config" / "lacuna" / "config.yaml"
    merged = _deep_merge(merged, _read_file(user_cfg))
    for name in ("lacuna.yaml", "lacuna.yml", "lacuna.json"):
        merged = _deep_merge(merged, _filter_project(_read_file(root_path / name),
                                                      str(root_path / name)))
    merged = _deep_merge(merged, _env_overrides())
    merged = _deep_merge(merged, overrides or {})
    merged["root"] = str(root_path)

    # Resolve relative paths against root so the CLI works from any cwd.
    for k, v in list(merged["paths"].items()):
        p = Path(v)
        merged["paths"][k] = str(p if p.is_absolute() else root_path / p)

    cfg = Section(merged)
    if use_cache and not overrides:
        _CACHE[key] = cfg
    return cfg


def ensure_dirs(cfg: Section) -> None:
    for key in ("db", "cache_db"):
        Path(cfg.paths[key]).parent.mkdir(parents=True, exist_ok=True)
    for key in ("artifacts", "digests", "logs"):
        Path(cfg.paths[key]).mkdir(parents=True, exist_ok=True)
