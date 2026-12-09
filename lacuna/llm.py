"""Backend-agnostic LLM access.

The engine treats a language model as an *optional accelerant*, never a
dependency: every backend here can be absent and the discovery core still runs
(see `graph.py`, `verify/`). What a backend buys is richer generation and an
extra, clearly-labelled class of adversarial review.

Backends, tried in configured order:

  anthropic       Official SDK (`pip install anthropic`) — preferred. Falls back
                  to a stdlib HTTPS call only when the SDK is not importable,
                  which is a real situation here: the system interpreter is
                  PEP-668 managed and `pip install` fails outside a venv.
  openai_compat   Any OpenAI-shaped /chat/completions endpoint: a local llama
                  server, ollama, vLLM, or a gateway such as headroom.
  cli             A subprocess command template (e.g. `claude -p <file>`), for
                  environments where credentials live in a CLI rather than in
                  the process environment.
  null            Refuses politely. Present so callers never branch on None.

Every call returns an LLMResponse carrying token counts and an estimated cost,
which the scheduler charges against the daily budget and the meta-learner uses
to rank operators by value *per dollar* rather than value alone.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import shlex
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

from .util import Timer, get_logger, http_get, jdump, jload, truncate

log = get_logger("lacuna.llm")

# USD per million tokens (input, output). Approximate and configurable — these
# feed budget accounting, not billing. Cache reads bill at ~0.1x input, cache
# writes at ~1.25x, which `_price` accounts for.
PRICING: dict[str, tuple[float, float]] = {
    "claude-fable-5": (10.0, 50.0),
    "claude-mythos-5": (10.0, 50.0),
    "claude-opus-5": (5.0, 25.0),
    "claude-opus-4-8": (5.0, 25.0),
    "claude-opus-4-7": (5.0, 25.0),
    "claude-opus-4-6": (5.0, 25.0),
    "claude-sonnet-5": (3.0, 15.0),
    "claude-sonnet-4-6": (3.0, 15.0),
    "claude-haiku-4-5": (1.0, 5.0),
}

# Models that reject temperature/top_p/top_k and the old fixed thinking budget.
# Sending either is a 400, so the adapter strips them rather than trusting config.
_NO_SAMPLING = (
    "claude-fable-5", "claude-mythos-5", "claude-opus-5",
    "claude-opus-4-8", "claude-opus-4-7", "claude-sonnet-5",
)

ANTHROPIC_VERSION = "2023-06-01"


class LLMUnavailable(RuntimeError):
    """No backend could serve the request. Callers degrade, they do not crash."""


@dataclass(slots=True)
class LLMResponse:
    text: str = ""
    parsed: Any = None          # populated when a json schema was requested
    model: str = ""
    backend: str = ""
    tokens_in: int = 0
    tokens_out: int = 0
    cache_read: int = 0
    cache_write: int = 0
    cost_usd: float = 0.0
    seconds: float = 0.0
    stop_reason: str = ""
    raw: dict = field(default_factory=dict)

    @property
    def tokens(self) -> int:
        return self.tokens_in + self.tokens_out


def _price(model: str, tin: int, tout: int, cache_read: int = 0, cache_write: int = 0) -> float:
    pin, pout = PRICING.get(model, PRICING.get(model.split("[")[0], (0.0, 0.0)))
    return (
        tin * pin
        + tout * pout
        + cache_read * pin * 0.1
        + cache_write * pin * 1.25
    ) / 1_000_000.0


# --------------------------------------------------------------------- backends


class Backend:
    name = "base"

    def available(self) -> bool:  # pragma: no cover - interface
        return False

    def complete(self, prompt: str, *, system: str = "", model: str = "",
                 max_tokens: int = 16000, schema: dict | None = None,
                 effort: str = "high", thinking: bool = True,
                 cache_system: bool = False, timeout: float = 180.0) -> LLMResponse:
        raise NotImplementedError

    def probe(self) -> tuple[bool, str]:
        """Cheap liveness check for `lacuna doctor`. Never raises."""
        try:
            r = self.complete("Reply with the single word: PONG", max_tokens=16,
                              thinking=False, effort="low", timeout=60)
            ok = "PONG" in r.text.upper()
            return ok, (r.text.strip()[:120] or "(empty response)")
        except Exception as exc:
            return False, f"{type(exc).__name__}: {truncate(str(exc), 200)}"


class AnthropicBackend(Backend):
    """Claude via the official SDK, with a stdlib HTTPS fallback.

    The fallback exists because the SDK is genuinely optional in this
    deployment, not as a shortcut: `.venv/bin/python` has it, the PEP-668
    system interpreter cannot install it. Whichever path runs, the request
    shape is identical.
    """

    name = "anthropic"

    def __init__(self, cfg):
        self.cfg = cfg
        self.model = cfg.llm.model
        self.api_key = (
            os.environ.get("ANTHROPIC_API_KEY")
            or os.environ.get("LACUNA_ANTHROPIC_API_KEY")
            or ""
        )
        self.base_url = os.environ.get("ANTHROPIC_BASE_URL", "https://api.anthropic.com")
        self._client = None
        try:
            import anthropic  # noqa: F401
            self._sdk = anthropic
        except ImportError:
            self._sdk = None

    def available(self) -> bool:
        return bool(self.api_key)

    def _client_or_none(self):
        if self._client is None and self._sdk is not None:
            self._client = self._sdk.Anthropic(api_key=self.api_key, base_url=self.base_url)
        return self._client

    def _build(self, prompt: str, system: str, model: str, max_tokens: int,
               schema: dict | None, effort: str, thinking: bool,
               cache_system: bool) -> dict:
        model = model or self.model
        body: dict[str, Any] = {
            "model": model,
            "max_tokens": max_tokens,
            "messages": [{"role": "user", "content": prompt}],
        }
        if system:
            if cache_system:
                # A stable operator preamble is worth caching; it is byte-identical
                # across every candidate an operator generates in a run.
                body["system"] = [{
                    "type": "text", "text": system,
                    "cache_control": {"type": "ephemeral"},
                }]
            else:
                body["system"] = system

        output_config: dict[str, Any] = {"effort": effort}
        if schema:
            # Structured outputs remove the whole "model wrote prose around the
            # JSON" failure mode, which otherwise costs a repair round-trip on
            # a meaningful fraction of calls.
            output_config["format"] = {"type": "json_schema", "schema": schema}
        body["output_config"] = output_config

        if thinking:
            body["thinking"] = {"type": "adaptive"}
        elif not any(model.startswith(m) for m in ("claude-fable-5", "claude-mythos-5")):
            # Fable/Mythos reject an explicit disable; everything else accepts it.
            body["thinking"] = {"type": "disabled"}

        # Sampling parameters are rejected outright on current models.
        if not any(model.startswith(m) for m in _NO_SAMPLING):
            temp = getattr(self.cfg.llm, "temperature", None)
            if temp is not None:
                body["temperature"] = temp
        return body

    def complete(self, prompt: str, *, system: str = "", model: str = "",
                 max_tokens: int = 16000, schema: dict | None = None,
                 effort: str = "high", thinking: bool = True,
                 cache_system: bool = False, timeout: float = 180.0) -> LLMResponse:
        if not self.api_key:
            raise LLMUnavailable("ANTHROPIC_API_KEY is not set")
        body = self._build(prompt, system, model, max_tokens, schema, effort,
                           thinking, cache_system)
        client = self._client_or_none()
        with Timer() as t:
            if client is not None:
                msg = client.messages.create(**body, timeout=timeout)
                payload = msg.model_dump()
            else:
                payload = self._raw_post(body, timeout)
        return self._to_response(payload, body["model"], t.seconds, schema)

    def _raw_post(self, body: dict, timeout: float) -> dict:
        import urllib.error
        import urllib.request

        req = urllib.request.Request(
            f"{self.base_url.rstrip('/')}/v1/messages",
            data=jdump(body).encode("utf-8"),
            headers={
                "content-type": "application/json",
                "x-api-key": self.api_key,
                "anthropic-version": ANTHROPIC_VERSION,
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return jload(resp.read().decode("utf-8"), fallback={}) or {}
        except urllib.error.HTTPError as exc:
            detail = ""
            try:
                detail = exc.read().decode("utf-8", "replace")[:400]
            except Exception:
                pass
            raise LLMUnavailable(f"anthropic HTTP {exc.code}: {detail}") from exc

    @staticmethod
    def _to_response(payload: dict, model: str, seconds: float,
                     schema: dict | None) -> LLMResponse:
        stop = payload.get("stop_reason") or ""
        # A refusal is a successful HTTP 200 with empty or partial content, so
        # reading content[0] unconditionally is how callers get a crash instead
        # of a handled outcome.
        text_parts = [
            b.get("text", "") for b in (payload.get("content") or [])
            if isinstance(b, dict) and b.get("type") == "text"
        ]
        text = "".join(text_parts).strip()
        usage = payload.get("usage") or {}
        tin = int(usage.get("input_tokens") or 0)
        tout = int(usage.get("output_tokens") or 0)
        cr = int(usage.get("cache_read_input_tokens") or 0)
        cw = int(usage.get("cache_creation_input_tokens") or 0)
        resp = LLMResponse(
            text=text, model=payload.get("model") or model, backend="anthropic",
            tokens_in=tin, tokens_out=tout, cache_read=cr, cache_write=cw,
            cost_usd=_price(model, tin, tout, cr, cw), seconds=seconds,
            stop_reason=stop, raw=payload,
        )
        if stop == "refusal":
            log.warning("anthropic refused the request (category=%s)",
                        (payload.get("stop_details") or {}).get("category"))
        if schema and text:
            resp.parsed = jload(text)
        return resp


class OpenAICompatBackend(Backend):
    """Any OpenAI-shaped /chat/completions endpoint.

    Covers local model servers (llama.cpp, ollama, vLLM) and gateways. Uses the
    installed `openai` SDK when present, else a stdlib POST.
    """

    name = "openai_compat"

    def __init__(self, cfg):
        self.cfg = cfg
        self.base_url = (os.environ.get("LACUNA_OPENAI_BASE_URL")
                         or cfg.llm.openai_base_url).rstrip("/")
        self.api_key = (
            os.environ.get("LACUNA_OPENAI_API_KEY")
            or os.environ.get("OPENAI_API_KEY")
            or ""
        )
        self.model = cfg.llm.openai_model
        try:
            import openai  # noqa: F401
            self._sdk = openai
        except ImportError:
            self._sdk = None

    def available(self) -> bool:
        return bool(self.base_url) and bool(self.api_key)

    def complete(self, prompt: str, *, system: str = "", model: str = "",
                 max_tokens: int = 16000, schema: dict | None = None,
                 effort: str = "high", thinking: bool = True,
                 cache_system: bool = False, timeout: float = 180.0) -> LLMResponse:
        if not self.api_key:
            raise LLMUnavailable("no API key for the OpenAI-compatible endpoint")
        messages = ([{"role": "system", "content": system}] if system else []) + [
            {"role": "user", "content": prompt}
        ]
        body: dict[str, Any] = {
            "model": model or self.model,
            "messages": messages,
            "max_tokens": max_tokens,
        }
        if schema:
            body["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "lacuna", "schema": schema, "strict": False},
            }
        with Timer() as t:
            payload = self._post(body, timeout)
        choice = ((payload.get("choices") or [{}])[0].get("message") or {})
        text = (choice.get("content") or "").strip()
        usage = payload.get("usage") or {}
        tin = int(usage.get("prompt_tokens") or 0)
        tout = int(usage.get("completion_tokens") or 0)
        resp = LLMResponse(
            text=text, model=body["model"], backend=self.name,
            tokens_in=tin, tokens_out=tout,
            cost_usd=_price(body["model"], tin, tout), seconds=t.seconds,
            stop_reason=(payload.get("choices") or [{}])[0].get("finish_reason") or "",
            raw=payload,
        )
        if schema and text:
            resp.parsed = jload(text)
        return resp

    def _post(self, body: dict, timeout: float) -> dict:
        import urllib.error
        import urllib.request

        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=jdump(body).encode("utf-8"),
            headers={"content-type": "application/json",
                     "authorization": f"Bearer {self.api_key}"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return jload(resp.read().decode("utf-8"), fallback={}) or {}
        except urllib.error.HTTPError as exc:
            detail = ""
            try:
                detail = exc.read().decode("utf-8", "replace")[:400]
            except Exception:
                pass
            raise LLMUnavailable(f"openai_compat HTTP {exc.code}: {detail}") from exc


class CLIBackend(Backend):
    """Drive a command-line assistant as a subprocess.

    For hosts where the credential lives in a CLI's own config rather than an
    environment variable. The prompt is passed via a temp file so it survives
    quoting, newlines and shell metacharacters intact.
    """

    name = "cli"

    def __init__(self, cfg):
        self.cfg = cfg
        self.template = cfg.llm.cli_command
        self.model = cfg.llm.model

    def available(self) -> bool:
        exe = self.template.split()[0] if self.template else ""
        return bool(exe) and shutil.which(exe) is not None

    def complete(self, prompt: str, *, system: str = "", model: str = "",
                 max_tokens: int = 16000, schema: dict | None = None,
                 effort: str = "high", thinking: bool = True,
                 cache_system: bool = False, timeout: float = 180.0) -> LLMResponse:
        full = prompt if not system else f"{system}\n\n---\n\n{prompt}"
        if schema:
            full += ("\n\nRespond with JSON only, matching this schema exactly. "
                     "No prose, no markdown fence.\n" + jdump(schema))
        with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False,
                                         encoding="utf-8") as fh:
            fh.write(full)
            path = fh.name
        try:
            # Tokenise the template first, then substitute into individual
            # arguments: no shell, so a model name or path can never become
            # extra commands.
            argv = [part.format(prompt_file=path, model=model or self.model)
                    for part in shlex.split(self.template)]
            with Timer() as t:
                proc = subprocess.run(argv, shell=False, capture_output=True,
                                      text=True, timeout=timeout,
                                      stdin=subprocess.DEVNULL)
            if proc.returncode != 0:
                raise LLMUnavailable(
                    f"cli exited {proc.returncode}: {truncate(proc.stderr, 300)}")
            text = proc.stdout.strip()
            if not text:
                raise LLMUnavailable(f"cli produced no output: {truncate(proc.stderr, 300)}")
            resp = LLMResponse(text=text, model=model or self.model, backend=self.name,
                               seconds=t.seconds)
            if schema:
                resp.parsed = jload(_strip_fence(text))
            return resp
        finally:
            Path(path).unlink(missing_ok=True)


class NullBackend(Backend):
    name = "null"

    def __init__(self, cfg=None):
        self.cfg = cfg

    def available(self) -> bool:
        return True

    def complete(self, *a: Any, **kw: Any) -> LLMResponse:
        raise LLMUnavailable("no language-model backend is configured")

    def probe(self) -> tuple[bool, str]:
        return False, "null backend (LLM-assisted operators disabled)"


BACKENDS = {
    "anthropic": AnthropicBackend,
    "openai_compat": OpenAICompatBackend,
    "cli": CLIBackend,
    "null": NullBackend,
}


def _strip_fence(text: str) -> str:
    t = text.strip()
    if t.startswith("```"):
        t = t.split("\n", 1)[-1]
        if t.rstrip().endswith("```"):
            t = t.rstrip()[:-3]
    return t.strip()


# ------------------------------------------------------------------- front end


class LLM:
    """Front door. Picks a backend, tracks spend, repairs malformed JSON."""

    def __init__(self, cfg, store=None):
        self.cfg = cfg
        self.store = store
        self.backends: list[Backend] = []
        for name in cfg.llm.backends:
            cls = BACKENDS.get(name)
            if cls is None:
                log.warning("unknown llm backend %r in config", name)
                continue
            try:
                self.backends.append(cls(cfg))
            except Exception as exc:  # a broken backend must not kill startup
                log.warning("backend %s failed to initialise: %s", name, exc)
        self._chosen: Backend | None = None
        self.calls = 0
        # Circuit breaker. A backend that is "configured" (key present, binary
        # on PATH) can still fail every call — expired credits, a dead proxy.
        # After `trip_after` consecutive hard failures it is taken out of
        # service for this process so callers degrade to deterministic paths
        # instead of paying a timeout on every idea.
        self.trip_after = 2
        self._consecutive_failures = 0
        self._tripped = False

    # -- selection ----------------------------------------------------------

    @property
    def backend(self) -> Backend:
        if self._chosen is None:
            for b in self.backends:
                if b.available():
                    self._chosen = b
                    break
            else:
                self._chosen = NullBackend(self.cfg)
        return self._chosen

    @property
    def enabled(self) -> bool:
        return not self._tripped and not isinstance(self.backend, NullBackend)

    def _record_failure(self, why: str) -> None:
        self._consecutive_failures += 1
        if self._consecutive_failures >= self.trip_after and not self._tripped:
            self._tripped = True
            log.warning("llm backend %s failed %d times in a row (%s); disabling "
                        "LLM-assisted stages for this run", self.backend.name,
                        self._consecutive_failures, truncate(why, 160))

    def doctor(self) -> list[dict]:
        """Live-probe every configured backend. Used by `lacuna doctor`."""
        out = []
        for b in self.backends:
            if isinstance(b, NullBackend):
                continue
            entry = {"backend": b.name, "configured": b.available()}
            if entry["configured"]:
                ok, detail = b.probe()
                entry["live"], entry["detail"] = ok, detail
            else:
                entry["live"] = False
                entry["detail"] = "not configured (missing key or endpoint)"
            out.append(entry)
        return out

    # -- budget -------------------------------------------------------------

    def budget_exhausted(self) -> tuple[bool, str]:
        if self.store is None:
            return False, ""
        spend = self.store.spend_today()
        cap_usd = self.cfg.budget.usd_per_day
        cap_tok = self.cfg.budget.tokens_per_day
        if cap_usd and spend["usd"] >= cap_usd:
            return True, f"daily spend cap reached (${spend['usd']:.2f} >= ${cap_usd:.2f})"
        if cap_tok and spend["tokens"] >= cap_tok:
            return True, f"daily token cap reached ({spend['tokens']} >= {cap_tok})"
        return False, ""

    # -- calls --------------------------------------------------------------

    def complete(self, prompt: str, *, system: str = "", model: str = "",
                 max_tokens: int | None = None, schema: dict | None = None,
                 effort: str = "high", thinking: bool = True,
                 cache_system: bool = False, retries: int = 2) -> LLMResponse:
        if self._tripped:
            raise LLMUnavailable("llm backend disabled after repeated failures")
        blocked, why = self.budget_exhausted()
        if blocked:
            raise LLMUnavailable(why)
        backend = self.backend
        max_tokens = max_tokens or self.cfg.llm.max_tokens
        last: Exception | None = None
        for attempt in range(retries + 1):
            try:
                resp = backend.complete(
                    prompt, system=system, model=model, max_tokens=max_tokens,
                    schema=schema, effort=effort, thinking=thinking,
                    cache_system=cache_system, timeout=self.cfg.llm.timeout_s,
                )
                self.calls += 1
                self._consecutive_failures = 0
                if self.store is not None:
                    self.store.add_spend(resp.cost_usd, resp.tokens, 1)
                return resp
            except LLMUnavailable as exc:
                self._record_failure(str(exc))
                raise
            except Exception as exc:
                last = exc
                if attempt < retries:
                    log.warning("llm call failed (%s), retrying: %s",
                                type(exc).__name__, truncate(str(exc), 160))
                    time.sleep(2 ** attempt)
                    continue
                self._record_failure(str(exc))
                raise LLMUnavailable(f"{type(exc).__name__}: {exc}") from exc
        raise LLMUnavailable(str(last))

    def json(self, prompt: str, schema: dict, *, system: str = "",
             model: str = "", max_tokens: int | None = None, effort: str = "high",
             thinking: bool = True, cache_system: bool = False,
             repair: bool = True) -> tuple[Any, LLMResponse]:
        """Structured call. Returns (parsed_or_None, response).

        Backends that support native schema enforcement never need the repair
        pass; the CLI and older endpoints sometimes do.
        """
        resp = self.complete(prompt, system=system, model=model, max_tokens=max_tokens,
                             schema=schema, effort=effort, thinking=thinking,
                             cache_system=cache_system)
        if resp.parsed is not None:
            return resp.parsed, resp
        parsed = jload(_strip_fence(resp.text))
        if parsed is not None:
            resp.parsed = parsed
            return parsed, resp
        if not repair:
            return None, resp
        fix = self.complete(
            "The following was supposed to be JSON matching a schema but did not "
            "parse. Return only the corrected JSON — no prose, no code fence.\n\n"
            f"SCHEMA:\n{jdump(schema)}\n\nMALFORMED:\n{truncate(resp.text, 6000)}",
            schema=schema, max_tokens=max_tokens, effort="low", thinking=False,
        )
        parsed = fix.parsed if fix.parsed is not None else jload(_strip_fence(fix.text))
        resp.cost_usd += fix.cost_usd
        resp.tokens_in += fix.tokens_in
        resp.tokens_out += fix.tokens_out
        resp.parsed = parsed
        return parsed, resp

    def panel(self, prompts: Sequence[tuple[str, str]], schema: dict, *,
              system: str = "", effort: str = "high") -> list[tuple[str, Any]]:
        """Run several differently-framed prompts over the same claim.

        Distinct lenses, not repeated samples: asking one model the same question
        three times mostly measures its sampling temperature, whereas asking it
        to attack a claim from correctness, from prior art, and from
        practicality surfaces genuinely different objections.
        """
        out: list[tuple[str, Any]] = []
        for label, prompt in prompts:
            try:
                parsed, _ = self.json(prompt, schema, system=system, effort=effort)
                out.append((label, parsed))
            except LLMUnavailable as exc:
                log.info("panel lens %s skipped: %s", label, exc)
        return out


_SINGLETON: dict[str, LLM] = {}


def get_llm(cfg, store=None) -> LLM:
    key = str(cfg.root)
    inst = _SINGLETON.get(key)
    if inst is None:
        inst = LLM(cfg, store)
        _SINGLETON[key] = inst
    elif store is not None and inst.store is not store:
        inst.store = store
    return inst


# ------------------------------------------------------------------ embeddings


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na > 0 and nb > 0 else 0.0


class Embedder:
    """Text embedding with deterministic feature-hashing fallback.

    Supports `hashing` (offline, zero-dependency), `openai`, `ollama`, or `auto`.
    """

    def __init__(self, cfg):
        self.cfg = cfg
        self.dim = max(64, int(getattr(cfg.llm, "embed_dim", 512) or 512))
        self.model = getattr(cfg.llm, "embed_model", "text-embedding-3-small")
        req = (getattr(cfg.llm, "embed_backend", "auto") or "auto").lower()
        self.api_key = (
            os.environ.get("LACUNA_OPENAI_API_KEY")
            or os.environ.get("OPENAI_API_KEY")
            or ""
        )
        self.openai_base = (
            os.environ.get("LACUNA_OPENAI_BASE_URL")
            or getattr(cfg.llm, "openai_base_url", "https://api.openai.com/v1")
        ).rstrip("/")
        self.ollama_base = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/")
        if req == "auto":
            self.backend = "openai" if self.api_key else "hashing"
        elif req in ("hashing", "openai", "ollama"):
            self.backend = req
        else:
            self.backend = "hashing"

    @property
    def is_semantic(self) -> bool:
        return self.backend in ("openai", "ollama")

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        if self.backend == "openai" and self.api_key:
            try:
                return self._embed_openai(texts)
            except Exception as exc:
                log.warning("openai embedding failed, falling back to hashing: %s",
                            truncate(str(exc), 120))
        elif self.backend == "ollama":
            try:
                return [self._embed_ollama(t) for t in texts]
            except Exception as exc:
                log.warning("ollama embedding failed, falling back to hashing: %s",
                            truncate(str(exc), 120))
        return [self._embed_hash(t) for t in texts]

    def embed_one(self, text: str) -> list[float]:
        return self.embed([text])[0]

    def _embed_hash(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        low = (text or "").lower()
        words = [w for w in low.split() if len(w) >= 2]
        feats = list(words)
        feats.extend(f"{words[i]}_{words[i + 1]}" for i in range(len(words) - 1))
        padded = f" {low} "
        feats.extend(padded[i:i + 4] for i in range(max(0, len(padded) - 3)))
        if not feats:
            return vec
        for f in feats:
            digest = hashlib.blake2b(f.encode("utf-8", "replace"), digest_size=8).digest()
            h = int.from_bytes(digest, "big")
            idx = h % self.dim
            sign = 1.0 if ((h >> 63) & 1) == 0 else -1.0
            vec[idx] += sign
        norm = math.sqrt(sum(x * x for x in vec))
        if norm > 0:
            vec = [x / norm for x in vec]
        return vec

    def _embed_openai(self, texts: Sequence[str]) -> list[list[float]]:
        import urllib.request
        body = {"model": self.model, "input": list(texts)}
        req = urllib.request.Request(
            f"{self.openai_base}/embeddings",
            data=jdump(body).encode("utf-8"),
            headers={"content-type": "application/json",
                     "authorization": f"Bearer {self.api_key}"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            payload = jload(resp.read().decode("utf-8"), fallback={}) or {}
        data = sorted(payload.get("data") or [], key=lambda d: d.get("index", 0))
        if len(data) != len(texts):
            raise RuntimeError("incomplete embedding response")
        return [list(d["embedding"]) for d in data]

    def _embed_ollama(self, text: str) -> list[float]:
        import urllib.request
        body = {"model": self.model, "prompt": text}
        req = urllib.request.Request(
            f"{self.ollama_base}/api/embeddings",
            data=jdump(body).encode("utf-8"),
            headers={"content-type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            payload = jload(resp.read().decode("utf-8"), fallback={}) or {}
        emb = payload.get("embedding")
        if not isinstance(emb, list) or not emb:
            raise RuntimeError("empty ollama embedding")
        return [float(x) for x in emb]


def get_embedder(cfg) -> Embedder:
    return Embedder(cfg)
