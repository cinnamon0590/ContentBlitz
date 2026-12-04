import pytest
from pydantic import BaseModel

from src.integrations.openai_client import (
    LLMService,
    ModerationClient,
    ProviderUnavailableError,
    _extract_json,
    create_chat_model,
    message_text,
)
from src.utils.observability import CostTracker
from tests.conftest import FailingChatModel, FakeChatModel


class Pick(BaseModel):
    choice: str
    score: int = 0


def test_text_and_tracking(config):
    tracker = CostTracker()
    llm = LLMService(config, tracker=tracker, chat_models={"smart": FakeChatModel(responder=lambda m: "hello")})
    assert llm.text("sys", "user") == "hello"
    assert llm.provider == "fake" and llm.describe("fast") == "fake:fake-fast"
    assert tracker.summary()["llm"]["fake"]["calls"] == 1
    # tier not injected reuses the injected model
    assert llm.model("fast") is llm.model("smart")


def test_structured_via_json_fallback(config):
    llm = LLMService(config, chat_models={"fast": FakeChatModel(
        responder=lambda m: 'Sure! ```json\n{"choice": "blog", "score": 3}\n```')})
    result = llm.structured(Pick, "sys", "user")
    assert result == Pick(choice="blog", score=3)


def test_structured_returns_none_on_garbage(config):
    llm = LLMService(config, chat_models={"fast": FakeChatModel(responder=lambda m: "no json here")})
    assert llm.structured(Pick, "sys", "user") is None


def test_fallback_model_used_when_primary_fails(config):
    llm = LLMService(config, chat_models={"smart": FailingChatModel()},
                     fallback_models={"smart": [FakeChatModel(responder=lambda m: "from fallback")]})
    assert llm.text("s", "u") == "from fallback"


def test_all_candidates_fail_raises(config):
    llm = LLMService(config, chat_models={"smart": FailingChatModel()})
    with pytest.raises(RuntimeError, match="All LLM candidates failed"):
        llm.text("s", "u")


def test_bind_tools_with_fallbacks(config):
    llm = LLMService(config, chat_models={"smart": FakeChatModel(responder=lambda m: "x")},
                     fallback_models={"smart": [FakeChatModel(responder=lambda m: "y")]})
    assert llm.bind_tools([]).invoke("hi").content == "x"


def test_create_chat_model_requires_keys(config):
    with pytest.raises(ProviderUnavailableError):
        create_chat_model("openai", "gpt-4o", 0, config)
    with pytest.raises(ProviderUnavailableError):
        create_chat_model("anthropic", "x", 0, config)
    with pytest.raises(ProviderUnavailableError):
        create_chat_model("gemini", "x", 0, config)
    with pytest.raises(ProviderUnavailableError):
        create_chat_model("nope", "x", 0, config)


def test_create_openai_model_with_key(config):
    config.secrets.openai_api_key = "sk-test"
    model = create_chat_model("openai", "gpt-4o-mini", 0.1, config)
    assert model.model_name == "gpt-4o-mini"
    llm = LLMService(config)
    assert llm.provider == "openai" and llm.model_name("smart") == "gpt-4o"
    assert len(llm.fallbacks("smart")) == 1


def test_extract_json_variants():
    assert _extract_json('{"a": 1}') == {"a": 1}
    assert _extract_json('prefix {"a": [1]} suffix') == {"a": [1]}
    assert _extract_json("noise [1, 2] noise") == [1, 2]
    with pytest.raises(ValueError):
        _extract_json("nothing")


def test_message_text_handles_content_blocks():
    from langchain_core.messages import AIMessage

    assert message_text(AIMessage(content=[{"type": "text", "text": "a"}, "b"])) == "ab"


class _FakeModerations:
    def __init__(self, flagged):
        self.flagged = flagged

    def create(self, model, input):
        class Cats:
            def model_dump(self_inner):
                return {"violence": self.flagged, "hate": False}

        class Item:
            flagged = self.flagged
            categories = Cats()

        class Resp:
            results = [Item()]

        return Resp()


class _FakeOpenAI:
    def __init__(self, flagged=False, boom=False):
        self.moderations = _FakeModerations(flagged)
        if boom:
            self.moderations.create = lambda **k: (_ for _ in ()).throw(RuntimeError("down"))


def test_moderation_flagged_and_clean():
    assert ModerationClient("k", client=_FakeOpenAI(flagged=True)).check("bad") == (True, ["violence"])
    assert ModerationClient("k", client=_FakeOpenAI(flagged=False)).check("fine") == (False, [])


def test_moderation_fails_open_and_disabled():
    assert ModerationClient("k", client=_FakeOpenAI(boom=True)).check("x") == (False, [])
    assert ModerationClient(None).check("x") == (False, [])
    assert ModerationClient("k", enabled=False, client=_FakeOpenAI(True)).check("x") == (False, [])


class _Recorder(FakeChatModel):
    """Records which structured-output method LLMService asks for."""

    def with_structured_output(self, schema, method="function_calling", **kwargs):  # type: ignore[override]
        self.calls.append(("method", method))
        return super().with_structured_output(schema, **kwargs)


def test_structured_uses_the_providers_method(config):
    config.llm["provider"] = "anthropic"  # anthropic block sets structured_output: json_schema
    llm = LLMService(config)
    recorder = _Recorder(responder=lambda m: '{"choice": "blog"}')
    recorder.calls = []
    llm._models["fast"] = recorder
    assert llm.structured(Pick, "sys", "user") == Pick(choice="blog")
    assert ("method", "json_schema") in recorder.calls


def test_create_chat_model_omits_temperature_when_none(config, monkeypatch):
    monkeypatch.setattr(config.secrets, "openai_api_key", "sk-test")
    assert create_chat_model("openai", "gpt-4o-mini", None, config).temperature is None
    assert create_chat_model("openai", "gpt-4o-mini", 0.3, config).temperature == 0.3


def test_create_chat_model_builds_claude_without_sampling(config, monkeypatch):
    pytest.importorskip("langchain_anthropic")
    config.llm["provider"] = "anthropic"
    monkeypatch.setattr(config.secrets, "anthropic_api_key", "sk-ant-test")
    model = create_chat_model("anthropic", "claude-sonnet-5-5", None, config)
    assert model.temperature is None and model.max_tokens == 16000


# ---- cross-provider fallback (text side of the "image chain" pattern) -------------------
class _Labeled(FakeChatModel):
    """Fake that answers with its own label, so tests can see which provider replied."""


def _chain_service(config, monkeypatch, *, keys=("openai", "anthropic", "gemini"), down=(), provider="openai"):
    """A real (non-injected) LLMService whose provider SDKs are replaced by fakes."""
    from src.integrations import openai_client

    config.llm["provider"] = provider
    for name in keys:
        monkeypatch.setattr(config.secrets, f"{'google' if name == 'gemini' else name}_api_key", "key")
    calls: list[str] = []

    def fake_create(provider_name, model, temperature, cfg):
        key = {"gemini": "google"}.get(provider_name, provider_name)
        if not getattr(cfg.secrets, f"{key}_api_key"):
            raise ProviderUnavailableError("no key")
        label = f"{provider_name}:{model}"
        if provider_name in down:
            failing = FailingChatModel()
            original = failing._generate

            def record_and_fail(*a, **k):
                calls.append(label)
                return original(*a, **k)

            object.__setattr__(failing, "_generate", record_and_fail)
            return failing

        def respond(messages):
            calls.append(label)
            return '{"choice": "' + label + '"}'

        return _Labeled(responder=respond)

    monkeypatch.setattr(openai_client, "create_chat_model", fake_create)
    return LLMService(config), calls


def test_chain_orders_active_provider_then_others(config, monkeypatch):
    llm, _ = _chain_service(config, monkeypatch)
    assert [c.label for c in llm.chain("smart")] == [
        "openai:gpt-4o", "openai:gpt-4.1-mini", "anthropic:claude-sonnet-5-5", "gemini:gemini-pro-latest"]
    assert [c.method for c in llm.chain("fast")][2] == "json_schema"  # Claude keeps its own settings


def test_chain_skips_providers_without_keys(config, monkeypatch):
    llm, _ = _chain_service(config, monkeypatch, keys=("openai", "gemini"))
    assert [c.label.split(":")[0] for c in llm.chain("smart")] == ["openai", "openai", "gemini"]


def test_chain_starts_with_the_selected_provider(config, monkeypatch):
    llm, _ = _chain_service(config, monkeypatch, provider="anthropic")
    assert [c.label for c in llm.chain("fast")] == [
        "anthropic:claude-haiku-5-5", "openai:gpt-4o-mini", "gemini:gemini-3.8-flash"]


def test_empty_provider_chain_stays_on_one_provider(config, monkeypatch):
    config.llm["provider_chain"] = []
    llm, _ = _chain_service(config, monkeypatch)
    assert {c.label.split(":")[0] for c in llm.chain("smart")} == {"openai"}


def test_openai_outage_falls_through_to_claude(config, monkeypatch):
    llm, calls = _chain_service(config, monkeypatch, down=("openai",))
    assert "anthropic:claude-sonnet-5-5" in llm.text("s", "u")
    assert calls == ["openai:gpt-4o", "openai:gpt-4.1-mini", "anthropic:claude-sonnet-5-5"]
    assert llm.served_by("smart") == "anthropic:claude-sonnet-5-5"
    assert "openai:gpt-4o failed" in llm.fallback_note("smart")


def test_no_fallback_note_when_primary_answers(config, monkeypatch):
    llm, _ = _chain_service(config, monkeypatch)
    llm.text("s", "u")
    assert llm.served_by("smart") == "openai:gpt-4o" and llm.fallback_note("smart") == ""


def test_structured_skips_a_dead_provider_without_retrying_it(config, monkeypatch):
    llm, calls = _chain_service(config, monkeypatch, down=("openai", "anthropic"))
    result = llm.structured(Pick, "sys", "user", tier="fast")
    assert result == Pick(choice="gemini:gemini-3.8-flash")
    # each dead model is called once (native only), not again in JSON mode
    assert calls.count("openai:gpt-4o-mini") == 1 and calls.count("anthropic:claude-haiku-5-5") == 1
    assert llm.served_by("fast") == "gemini:gemini-3.8-flash"


def test_structured_unparsable_native_output_gets_json_mode_on_same_model(config):
    class NativeBroken(FakeChatModel):
        def with_structured_output(self, schema, **kwargs):  # type: ignore[override]
            raise ValueError("schema not supported")

    llm = LLMService(config, chat_models={"fast": NativeBroken(responder=lambda m: '{"choice": "json-mode"}')})
    assert llm.structured(Pick, "s", "u") == Pick(choice="json-mode")


def test_structured_bad_request_gets_json_mode_on_same_model(config):
    class BadRequest(Exception):
        status_code = 400

    class Rejects(FakeChatModel):
        def with_structured_output(self, schema, **kwargs):  # type: ignore[override]
            raise BadRequest("forced tool calls are not supported")

    llm = LLMService(config, chat_models={"fast": Rejects(responder=lambda m: '{"choice": "ok"}')})
    assert llm.structured(Pick, "s", "u") == Pick(choice="ok")


def test_structured_tries_next_model_when_json_mode_output_is_garbage(config):
    llm = LLMService(config, chat_models={"fast": FakeChatModel(responder=lambda m: "no json")},
                     fallback_models={"fast": [("gemini:x", FakeChatModel(responder=lambda m: '{"choice": "g"}'))]})
    assert llm.structured(Pick, "s", "u") == Pick(choice="g") and llm.served_by("fast") == "gemini:x"


def test_bind_tools_falls_through_to_another_provider(config, monkeypatch):
    llm, _ = _chain_service(config, monkeypatch, down=("openai",))
    reply = llm.bind_tools([]).invoke("hi")
    assert "anthropic:claude-sonnet-5-5" in reply.content


def test_served_by_is_tracked_per_thread(config):
    import threading

    llm = LLMService(config, chat_models={"smart": FailingChatModel()},
                     fallback_models={"smart": [("anthropic:c", FakeChatModel(responder=lambda m: "x"))]})
    llm.text("s", "u")
    seen = []
    worker = threading.Thread(target=lambda: seen.append(llm.served_by("smart")))
    worker.start()
    worker.join()
    assert llm.served_by("smart") == "anthropic:c" and seen == ["fake:fake-smart"]
