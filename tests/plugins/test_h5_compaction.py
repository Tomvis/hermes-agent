"""h5-compaction (HERMES-181): an automatic compaction keeps every topic of the chat.

Core turns the last three user messages into a FOCUS TOPIC and tells the summarizer to give them 60-70% of
the summary and to shorten or omit the rest. In a chat with several unrelated topics that asks for the older
ones to be lost.
"""

from __future__ import annotations

import importlib.util
import inspect
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from agent.context_compressor import ContextCompressor

_ROOT = Path(__file__).resolve().parents[2]
_PLUGIN_INIT = _ROOT / "plugins" / "h5-compaction" / "__init__.py"
_PATCHED = ("_derive_auto_focus_topic", "_build_summary_prompt")


def _load_plugin():
    spec = importlib.util.spec_from_file_location("h5_compaction_under_test", _PLUGIN_INIT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _current() -> dict:
    """What the class resolves each name to; upstream defines them on mixins (v1.1.2), the patch on the class."""
    return {name: inspect.getattr_static(ContextCompressor, name) for name in _PATCHED}


@pytest.fixture(autouse=True)
def _restore_compressor():
    """The patch is class-wide; leave the class as other tests expect it."""
    own = {name: ContextCompressor.__dict__[name] for name in _PATCHED if name in ContextCompressor.__dict__}
    yield
    for name in _PATCHED:
        if name in own:
            setattr(ContextCompressor, name, own[name])
        elif name in ContextCompressor.__dict__:
            delattr(ContextCompressor, name)


@pytest.fixture
def plugin():
    mod = _load_plugin()
    assert mod.patch_compressor() is True
    return mod


def _chat() -> list[dict]:
    """Three finished topics; only the last is recent."""
    rows = [{"role": "system", "content": "You are Hermes."}]
    for topic in ("Download Fantasia", "Are any alerts firing in Grafana?", "Play Demiurgus in the living room"):
        for i in range(4):
            rows.append({"role": "user", "content": f"{topic} ({i})"})
            rows.append({"role": "assistant", "content": f"Done: {topic} ({i}). " + "detail " * 400})
    return rows


def _compact(*, previous_summary: str | None = None, **kwargs) -> str:
    """Run the real compaction with the LLM faked; return the summarizer's instructions."""
    with patch("agent.context_compressor.get_model_context_length", return_value=100_000):
        compressor = ContextCompressor(model="test/model", quiet_mode=True, protect_first_n=1, protect_last_n=2)
    compressor.tail_token_budget = 500
    compressor._previous_summary = previous_summary
    sent: list[list[dict]] = []

    def fake_llm(**call):
        sent.append(call["messages"])
        response = MagicMock()
        response.choices = [MagicMock()]
        response.choices[0].message.content = "## Goal\nOK"
        return response

    with patch("agent.context_compressor.call_llm", fake_llm):
        compressor.compress(_chat(), current_tokens=90_000, **kwargs)
    assert sent, "no summary request was made"
    return sent[0][0]["content"]


def test_core_still_tells_the_summarizer_to_drop_older_topics():
    """What the plugin exists for. If this fails after an upstream merge, re-check whether it is still needed."""
    instructions = _compact()
    assert "FOCUS TOPIC" in instructions and "omit if truly irrelevant" in instructions


def test_automatic_compaction_has_no_focus_and_asks_for_every_topic(plugin):
    instructions = _compact()
    assert "FOCUS TOPIC" not in instructions
    assert instructions.endswith(plugin.COVERAGE_RULE)


def test_a_repeated_compaction_asks_for_every_topic_too(plugin):
    instructions = _compact(previous_summary="## Goal\nEarlier work")
    assert "FOCUS TOPIC" not in instructions
    assert instructions.endswith(plugin.COVERAGE_RULE)


def test_a_focus_the_user_asked_for_is_untouched(plugin):
    """/compress <focus> asks for exactly that weighting."""
    instructions = _compact(focus_topic="Fantasia")
    assert 'FOCUS TOPIC: "Fantasia"' in instructions
    assert plugin.COVERAGE_RULE not in instructions


def test_patch_is_idempotent(plugin):
    before = _current()
    assert plugin.patch_compressor() is True
    assert _current() == before
    assert _compact().count(plugin.COVERAGE_RULE) == 1


@pytest.mark.parametrize("name", _PATCHED)
def test_patch_refuses_a_compressor_without_the_expected_internals(name, monkeypatch, caplog):
    plugin = _load_plugin()
    owner = next(cls for cls in ContextCompressor.__mro__ if name in cls.__dict__)
    monkeypatch.delattr(owner, name)
    other = next(n for n in _PATCHED if n != name)
    before = inspect.getattr_static(ContextCompressor, other)
    assert plugin.patch_compressor() is False
    assert inspect.getattr_static(ContextCompressor, other) is before
    assert "h5-compaction" in caplog.text


@pytest.mark.parametrize("enabled", [True, False])
def test_the_bundled_plugin_patches_only_when_enabled(enabled, tmp_path, monkeypatch):
    """Real discovery from the repo's plugins dir, as the image runs it."""
    import hermes_yaml as yaml
    from hermes_cli import plugins

    home = tmp_path / "hermes-home"
    home.mkdir()
    config = {"plugins": {"enabled": ["h5-compaction"]}} if enabled else {}
    (home / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.delenv("HERMES_BUNDLED_PLUGINS", raising=False)
    plugins._reset_plugin_managers_for_tests()
    try:
        plugins.discover_plugins(force=True)
        if enabled:
            loaded = plugins.get_plugin_manager()._plugins["h5-compaction"]
            assert not loaded.error
            assert loaded.manifest.kind == "standalone" and loaded.manifest.source == "bundled"
            assert not (loaded.tools_registered or loaded.hooks_registered or loaded.commands_registered
                        or loaded.middleware_registered)
        patched = getattr(ContextCompressor._build_summary_prompt, "__h5_compaction__", False)
        assert patched is enabled
    finally:
        plugins._reset_plugin_managers_for_tests()
