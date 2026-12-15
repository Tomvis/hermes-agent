"""h5-voice (REQ-4): a Home Assistant session's first turn does not wait on Hindsight recall.

The vendored plugin joins its first-turn recall for up to ``_PREFETCH_JOIN_SECONDS`` (3 s); recall
on .101 takes 2.2-3.5 s, so HA voice first turns paid ~3 s and rarely got memory. The plugin starts
that recall in the background instead; its result reaches the next turn, as a late one already did.
"""

from __future__ import annotations

import importlib.util
import sys
import threading
import time
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[2]
_PLUGIN_INIT = _ROOT / "plugins" / "h5-voice" / "__init__.py"
_RECALL_S = 0.6


def _load_plugin():
    spec = importlib.util.spec_from_file_location("h5_voice_under_test", _PLUGIN_INIT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def hindsight(monkeypatch):
    import plugins.memory.hindsight as hs

    original = hs.HindsightMemoryProvider.prefetch
    yield hs
    # The patch is class-wide; leave the class as other tests expect it.
    hs.HindsightMemoryProvider.prefetch = original


@pytest.fixture
def patched(hindsight):
    plugin = _load_plugin()
    assert plugin.patch_hindsight() is True
    return plugin


def _provider(hs, session_id: str, *, calls: list | None = None):
    provider = hs.HindsightMemoryProvider()
    provider._session_id = session_id
    calls = calls if calls is not None else []

    def slow_recall(query: str):
        calls.append(query)
        time.sleep(_RECALL_S)
        return f"- fact for {query}", 1

    provider._do_recall = slow_recall
    return provider


def _timed(fn):
    start = time.monotonic()
    out = fn()
    return out, time.monotonic() - start


def test_ha_first_turn_returns_without_waiting(hindsight, patched):
    provider = _provider(hindsight, "ha-01M9890K0SB8598P9ZW8BYB9HK")

    out, took = _timed(lambda: provider.prefetch("tell Tom", session_id=provider._session_id))

    assert out == ""
    assert took < _RECALL_S / 2
    assert provider._prefetch_queued is True  # the recall still runs, in the background


def test_ha_first_turn_recall_reaches_the_next_turn(hindsight, patched):
    calls: list = []
    provider = _provider(hindsight, "ha-abc", calls=calls)
    provider.prefetch("tell Tom", session_id="ha-abc")
    provider._prefetch_thread.join(timeout=5)

    out = provider.prefetch("and again", session_id="ha-abc")

    assert "- fact for tell Tom" in out
    assert calls == ["tell Tom"]
    assert provider.recall_status() is not None


def test_other_sessions_keep_the_first_turn_wait(hindsight, patched):
    provider = _provider(hindsight, "telegram-123")

    out, took = _timed(lambda: provider.prefetch("hello", session_id="telegram-123"))

    assert "- fact for hello" in out
    assert took >= _RECALL_S * 0.9


def test_ha_later_turns_are_unchanged(hindsight, patched):
    provider = _provider(hindsight, "ha-abc")
    provider.prefetch("first", session_id="ha-abc")
    provider._prefetch_thread.join(timeout=5)
    provider.prefetch("second", session_id="ha-abc")  # consumes the first result
    provider.queue_prefetch("second", session_id="ha-abc")  # post-turn warm-up, as run_agent does

    out, took = _timed(lambda: provider.prefetch("third", session_id="ha-abc"))

    assert "- fact for second" in out  # joined the warm-up like the stock plugin
    assert took > 0.1


def test_session_id_falls_back_to_the_provider_session(hindsight, patched):
    provider = _provider(hindsight, "ha-abc")

    out, took = _timed(lambda: provider.prefetch("tell Tom"))

    assert out == "" and took < _RECALL_S / 2


def test_recall_sync_is_left_alone(hindsight, patched):
    provider = _provider(hindsight, "ha-abc")
    provider._recall_sync = True

    out, took = _timed(lambda: provider.prefetch("tell Tom", session_id="ha-abc"))

    assert "- fact for tell Tom" in out
    assert took >= _RECALL_S * 0.9


def test_disabled_recall_starts_nothing(hindsight, patched):
    provider = _provider(hindsight, "ha-abc")
    provider._recall_disabled = lambda: True

    assert provider.prefetch("tell Tom", session_id="ha-abc") == ""
    assert provider._prefetch_thread is None


def test_patch_is_idempotent(hindsight, patched):
    first = hindsight.HindsightMemoryProvider.prefetch
    assert patched.patch_hindsight() is True
    assert hindsight.HindsightMemoryProvider.prefetch is first


def test_patch_refuses_a_plugin_without_the_expected_internals(hindsight, monkeypatch, caplog):
    plugin = _load_plugin()
    monkeypatch.delattr(hindsight.HindsightMemoryProvider, "_finish_prefetch")  # Hindsight-only
    original = hindsight.HindsightMemoryProvider.prefetch

    assert plugin.patch_hindsight() is False
    assert hindsight.HindsightMemoryProvider.prefetch is original
    assert any("h5-voice" in r.getMessage() for r in caplog.records)


def test_vendored_plugin_still_has_the_patched_internals(hindsight):
    """Fails after a Hindsight re-vendor that renamed what the patch relies on."""
    plugin = _load_plugin()
    provider = hindsight.HindsightMemoryProvider()
    missing = [name for name in plugin.REQUIRED_ATTRS if not hasattr(provider, name)]
    assert missing == []


def test_register_patches(hindsight):
    plugin = _load_plugin()
    plugin.register(object())
    assert getattr(hindsight.HindsightMemoryProvider.prefetch, "__h5_voice__", False) is True


def test_concurrent_ha_first_turns_each_queue_once(hindsight, patched):
    calls: list = []
    providers = [_provider(hindsight, f"ha-{i}", calls=calls) for i in range(4)]
    threads = [threading.Thread(target=p.prefetch, args=("q",), kwargs={"session_id": p._session_id})
               for p in providers]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5)
    for p in providers:
        p._prefetch_thread.join(timeout=5)
    assert len(calls) == 4


def _discover(tmp_path, monkeypatch, config: dict):
    """Real discovery from the repo's plugins dir, as the image (/opt/hermes) runs it."""
    import hermes_yaml as yaml
    from hermes_cli import plugins

    home = tmp_path / "hermes-home"
    home.mkdir()
    (home / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.delenv("HERMES_BUNDLED_PLUGINS", raising=False)
    plugins._reset_plugin_managers_for_tests()
    plugins.discover_plugins(force=True)
    return plugins.get_plugin_manager()


def test_enabled_bundled_plugin_patches_with_no_surface(hindsight, tmp_path, monkeypatch):
    from hermes_cli import plugins

    try:
        mgr = _discover(tmp_path, monkeypatch, {"plugins": {"enabled": ["h5-voice"]}})
        [row] = [p for p in mgr.list_plugins() if p["name"] == "h5-voice"]
        assert row["enabled"] is True and not row.get("error"), row
        loaded = mgr._plugins["h5-voice"]
        assert loaded.manifest.kind == "standalone" and loaded.manifest.source == "bundled"
        assert not (loaded.tools_registered or loaded.hooks_registered or loaded.commands_registered
                    or loaded.middleware_registered)
        assert getattr(hindsight.HindsightMemoryProvider.prefetch, "__h5_voice__", False) is True
    finally:
        plugins._reset_plugin_managers_for_tests()


def test_not_patched_unless_enabled(hindsight, tmp_path, monkeypatch):
    from hermes_cli import plugins

    try:
        _discover(tmp_path, monkeypatch, {})
        assert not getattr(hindsight.HindsightMemoryProvider.prefetch, "__h5_voice__", False)
    finally:
        plugins._reset_plugin_managers_for_tests()
