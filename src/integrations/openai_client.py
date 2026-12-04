"""LLM provider abstraction (OpenAI by default) with model fallbacks.

Every agent talks to the LLM through :class:`LLMService`, never to a provider SDK
directly. That gives us:

* **Provider switching** — ``LLM_PROVIDER=openai|anthropic|gemini`` (no code changes).
* **Model tiers** — ``smart`` for writing and synthesis, ``fast`` (cheaper) for routing,
  scoring and prompt enhancement. This is the main cost-control lever.
* **Fallbacks** — if the primary model errors, the provider's fallback models are tried,
  then the same tier on the next provider in ``llm.provider_chain`` (OpenAI → Claude →
  Gemini by default), the way the image chain falls through to another provider.
  Providers without an API key are skipped. :meth:`LLMService.served_by` reports which
  model actually answered, so provenance stays truthful after a fallback.
* **Testability** — tests inject fake chat models via ``chat_models=``.
"""

from __future__ import annotations

import json
import re
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, TypeVar

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.runnables import Runnable
from pydantic import BaseModel

from src.core.config import AppConfig
from src.utils.observability import CostTracker, get_logger

log = get_logger("llm")
T = TypeVar("T", bound=BaseModel)


class ProviderUnavailableError(RuntimeError):
    """Raised when a provider's package or API key is missing."""


def create_chat_model(provider: str, model: str, temperature: float | None, config: AppConfig) -> BaseChatModel:
    """Factory for LangChain chat models. Optional providers are imported lazily.

    ``temperature=None`` sends no sampling parameter (required by models that reject
    non-default values, such as Claude Sonnet 5.5 and Claude Haiku 5.5).
    """
    timeout = config.llm.get("request_timeout_s", 60)
    retries = config.llm.get("max_retries", 2)
    secrets = config.secrets
    sampling = {} if temperature is None else {"temperature": temperature}
    if provider == "openai":
        if not secrets.openai_api_key:
            raise ProviderUnavailableError("OPENAI_API_KEY is not set")
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=model,
            **sampling,
            timeout=timeout,
            max_retries=retries,
            api_key=secrets.openai_api_key,
        )
    if provider == "anthropic":
        if not secrets.anthropic_api_key:
            raise ProviderUnavailableError("ANTHROPIC_API_KEY is not set")
        try:
            from langchain_anthropic import ChatAnthropic
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise ProviderUnavailableError("pip install langchain-anthropic") from exc
        return ChatAnthropic(model=model, **sampling, timeout=timeout, max_retries=retries,
                             max_tokens=config.provider_settings("anthropic").get("max_tokens", 16000),
                             api_key=secrets.anthropic_api_key)
    if provider == "gemini":
        if not secrets.google_api_key:
            raise ProviderUnavailableError("GOOGLE_API_KEY is not set")
        try:
            from langchain_google_genai import ChatGoogleGenerativeAI
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise ProviderUnavailableError("pip install langchain-google-genai") from exc
        return ChatGoogleGenerativeAI(model=model, **sampling, timeout=timeout,
                                      max_retries=retries, google_api_key=secrets.google_api_key)
    raise ProviderUnavailableError(f"Unknown LLM provider '{provider}'")


def _extract_json(text: str) -> Any:
    """Parse the first JSON object/array found in ``text`` (tolerates ```json fences)."""
    text = text.strip()
    fenced = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if fenced:
        text = fenced.group(1).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    for open_ch, close_ch in (("{", "}"), ("[", "]")):
        start, end = text.find(open_ch), text.rfind(close_ch)
        if start != -1 and end > start:
            try:
                return json.loads(text[start : end + 1])
            except json.JSONDecodeError:
                continue
    raise ValueError("no JSON found in model output")


def message_text(message: BaseMessage) -> str:
    content = message.content
    if isinstance(content, str):
        return content
    parts = [p.get("text", "") if isinstance(p, dict) else str(p) for p in content]
    return "".join(parts)


@dataclass
class Candidate:
    """One model in a tier's fallback chain."""

    label: str  # "provider:model", as recorded in provenance
    model: BaseChatModel
    method: str = "function_calling"  # native structured-output method for this provider


def _is_bad_request(exc: Exception) -> bool:
    """A 400 means the provider is up but rejected this request shape (e.g. a schema feature)."""
    return getattr(exc, "status_code", None) == 400


class LLMService:
    """Tiered, fallback-aware access to chat models, across providers."""

    def __init__(
        self,
        config: AppConfig,
        tracker: CostTracker | None = None,
        chat_models: dict[str, BaseChatModel] | None = None,
        fallback_models: dict[str, list[BaseChatModel | tuple[str, BaseChatModel]]] | None = None,
    ):
        self.config = config
        self.tracker = tracker
        self._models: dict[str, BaseChatModel] = dict(chat_models or {})
        self._injected_fallbacks = dict(fallback_models or {})
        self._chains: dict[str, list[Candidate]] = {}
        self._injected = chat_models is not None
        self._lock = threading.Lock()
        self._local = threading.local()  # which model answered last, per thread (parallel campaign branches)

    # ---- model construction -------------------------------------------------------
    @property
    def provider(self) -> str:
        return "fake" if self._injected else self.config.llm_provider

    def model_name(self, tier: str = "smart") -> str:
        if self._injected:
            return f"fake-{tier}"
        return self.config.model_for(tier)

    def describe(self, tier: str = "smart") -> str:
        """The configured primary model for ``tier``, e.g. ``openai:gpt-4o``."""
        return f"{self.provider}:{self.model_name(tier)}"

    def model(self, tier: str = "smart") -> BaseChatModel:
        if tier not in self._models:
            if self._injected:
                # Tests may inject only one tier; reuse it.
                self._models[tier] = next(iter(self._models.values()))
            else:
                self._models[tier] = create_chat_model(
                    self.config.llm_provider, self.config.model_for(tier), self.config.temperature_for(tier),
                    self.config,
                )
        return self._models[tier]

    def _build(self, provider: str, name: str, tier: str) -> Candidate | None:
        try:
            model = create_chat_model(provider, name, self.config.temperature_for(tier, provider), self.config)
        except ProviderUnavailableError as exc:
            log.info("skipping %s:%s in the fallback chain: %s", provider, name, exc)
            return None
        return Candidate(f"{provider}:{name}", model, self.config.structured_output_method(provider))

    def chain(self, tier: str = "smart") -> list[Candidate]:
        """Every model to try for ``tier``, in order (built once, lazily).

        1. the active provider's tier model, 2. that provider's fallback models,
        3. the same tier on each other provider in ``llm.provider_chain`` (with that
        provider's own sampling and structured-output settings).
        """
        with self._lock:
            if tier in self._chains:
                return self._chains[tier]
            if self._injected:
                chain = [Candidate(self.describe(tier), self.model(tier))]
                for index, item in enumerate(self._injected_fallbacks.get(tier, []), 1):
                    label, model = item if isinstance(item, tuple) else (f"fake:fallback-{index}", item)
                    chain.append(Candidate(label, model))
            else:
                chain = [Candidate(self.describe(tier), self.model(tier), self.config.structured_output_method())]
                for name in self.config.model_fallbacks():
                    chain.append(self._build(self.config.llm_provider, name, tier))
                for other in self.config.provider_chain()[1:]:
                    chain.append(self._build(other, self.config.model_for(tier, other), tier))
                chain = [c for c in chain if c is not None]
            self._chains[tier] = chain
            return chain

    def fallbacks(self, tier: str = "smart") -> list[BaseChatModel]:
        """Models tried after the primary, in order (same provider first, then other providers)."""
        return [c.model for c in self.chain(tier)[1:]]

    def _callbacks(self) -> list:
        return [self.tracker] if self.tracker else []

    # ---- which model answered -----------------------------------------------------
    def _record(self, tier: str, candidate: Candidate, index: int) -> None:
        served = getattr(self._local, "served", None)
        if served is None:
            served = self._local.served = {}
        served[tier] = candidate.label
        if index:
            log.warning("LLM fallback: %s answered for the %s tier (primary %s failed)",
                        candidate.label, tier, self.describe(tier))

    def served_by(self, tier: str = "smart") -> str:
        """The model that answered the last ``tier`` call on this thread (the primary if none yet)."""
        return (getattr(self._local, "served", None) or {}).get(tier, self.describe(tier))

    def fallback_note(self, tier: str = "smart") -> str:
        """A provenance note when the last ``tier`` call was answered by a fallback model, else ``""``."""
        served = self.served_by(tier)
        if served == self.describe(tier):
            return ""
        return f"LLM fallback: {self.describe(tier)} failed, so {served} wrote this."

    # ---- invocation ---------------------------------------------------------------
    def invoke(self, messages: Sequence[BaseMessage], tier: str = "smart") -> AIMessage:
        """Invoke the tier's model, falling through the chain (same provider, then other providers)."""
        last_error: Exception | None = None
        for index, candidate in enumerate(self.chain(tier)):
            try:
                result = candidate.model.invoke(list(messages), config={"callbacks": self._callbacks()})
            except Exception as exc:  # noqa: BLE001 - any provider error triggers fallback
                last_error = exc
                log.warning("LLM call failed on %s: %s", candidate.label, exc)
                continue
            self._record(tier, candidate, index)
            return result
        raise RuntimeError(f"All LLM candidates failed: {last_error}") from last_error

    def text(self, system: str, user: str, tier: str = "smart") -> str:
        return message_text(self.invoke([SystemMessage(system), HumanMessage(user)], tier))

    def structured(self, schema: type[T], system: str, user: str, tier: str = "fast") -> T | None:
        """Return a validated ``schema`` instance, or ``None`` if every model and strategy fails.

        For each model in the chain:

        * Strategy 1: native structured output, using that provider's method (function
          calling, or ``json_schema`` where forced tool calls are a 400).
        * Strategy 2: if the model answered but the output didn't parse (or the request
          shape was rejected), ask the same model for JSON in plain text and parse it.

        A provider error (outage, auth, timeout) skips straight to the next model, so a
        dead provider isn't called twice.
        """
        messages = [SystemMessage(system), HumanMessage(user)]
        json_messages = [SystemMessage(system + "\n\nRespond ONLY with a JSON object matching this JSON schema "
                                       "(no prose):\n" + json.dumps(schema.model_json_schema())),
                         HumanMessage(user)]
        callbacks = {"callbacks": self._callbacks()}
        for index, candidate in enumerate(self.chain(tier)):
            try:
                runnable = candidate.model.with_structured_output(schema, method=candidate.method)
                result = runnable.invoke(messages, config=callbacks)
                parsed = result if isinstance(result, schema) else schema.model_validate(result)
                self._record(tier, candidate, index)
                return parsed
            except (NotImplementedError, ValueError, TypeError, KeyError) as exc:
                # ValueError covers pydantic ValidationError and LangChain's OutputParserException.
                log.info("native structured output from %s didn't parse (%s); trying JSON mode",
                         candidate.label, exc)
            except Exception as exc:  # noqa: BLE001
                if not _is_bad_request(exc):
                    log.warning("structured call failed on %s: %s", candidate.label, exc)
                    continue
                log.info("%s rejected native structured output (%s); trying JSON mode", candidate.label, exc)
            try:
                raw = message_text(candidate.model.invoke(json_messages, config=callbacks))
                parsed = schema.model_validate(_extract_json(raw))
            except Exception as exc:  # noqa: BLE001
                log.warning("JSON-mode structured output failed on %s for %s: %s",
                            candidate.label, schema.__name__, exc)
                continue
            self._record(tier, candidate, index)
            return parsed
        log.warning("structured output failed for %s on every model", schema.__name__)
        return None

    def bind_tools(self, tools: Sequence[Any], tier: str = "smart") -> Runnable:
        """Model with tools bound, plus bound fallbacks across providers, for agent ↔ ToolNode loops."""
        bound = [c.model.bind_tools(list(tools)) for c in self.chain(tier)]
        runnable = bound[0].with_fallbacks(bound[1:]) if len(bound) > 1 else bound[0]
        return runnable.with_config({"callbacks": self._callbacks()})


class ModerationClient:
    """Thin wrapper over the (free) OpenAI moderation endpoint. Fails open with a warning."""

    def __init__(self, api_key: str | None, enabled: bool = True, client: Any = None):
        self.enabled = enabled and bool(api_key or client)
        self._client = client
        self._api_key = api_key

    def _get_client(self) -> Any:
        if self._client is None:
            from openai import OpenAI

            self._client = OpenAI(api_key=self._api_key)
        return self._client

    def check(self, text: str) -> tuple[bool, list[str]]:
        """Return ``(flagged, categories)``."""
        if not self.enabled or not text.strip():
            return False, []
        try:
            result = self._get_client().moderations.create(model="omni-moderation-latest", input=text[:8000])
            item = result.results[0]
            categories = item.categories.model_dump() if hasattr(item.categories, "model_dump") else dict(item.categories)
            flagged_cats = [name for name, hit in categories.items() if hit]
            return bool(item.flagged), flagged_cats
        except Exception as exc:  # noqa: BLE001 - moderation outage must not block the app
            log.warning("moderation API unavailable: %s", exc)
            return False, []
