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


@pytest.fixture(autouse=True)
def _restore_gateway_warmup():
    """Discovery tests register the plugin for real: keep a loaded gateway's warm-up as other tests expect it."""
    module = sys.modules.get("gateway.run")
    original = getattr(module, "_warm_turn_machinery_sync", None)
    yield
    if original is not None:
        module._warm_turn_machinery_sync = original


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


# --- HERMES-174: the boot warm-up also takes the first agent build's one-time imports -------------------
#
# The first agent build in a gateway process imported ``openai`` (~1.1 s) and the memory provider's client
# (``hindsight_client``, ~2 s: pydantic schemas for ~300 generated API methods) on the turn's hot path: an
# HA first turn after every restart waited ~3 s more than any later one. The plugin wraps the gateway's
# boot warm-up, which already runs before the inbound gate opens, to import both there.

import types


@pytest.fixture
def fake_gateway(monkeypatch):
    """A loaded ``gateway.run`` with the warm-up the startup path calls (stands in for the 2 s real import)."""
    calls: list = []
    mod = types.ModuleType("gateway.run")

    def _warm_turn_machinery_sync() -> int:
        calls.append("core")
        return 7

    mod._warm_turn_machinery_sync = _warm_turn_machinery_sync
    monkeypatch.setitem(sys.modules, "gateway.run", mod)
    return mod, calls


@pytest.fixture
def first_build(monkeypatch):
    """Records what the wrapper warms instead of importing the real clients."""
    plugin = _load_plugin()
    warmed: list = []
    monkeypatch.setattr(plugin, "_warm_openai", lambda: warmed.append("openai"))
    monkeypatch.setattr(plugin, "_warm_memory_provider", lambda: warmed.append("memory"))
    monkeypatch.setattr(plugin, "_warm_relay_hook", lambda: warmed.append("relay"))
    return plugin, warmed


def test_register_wraps_the_gateway_warmup(hindsight, fake_gateway, first_build):
    mod, calls = fake_gateway
    plugin, warmed = first_build
    plugin.register(object())
    assert mod._warm_turn_machinery_sync() == 7
    assert calls == ["core"] and warmed == ["openai", "memory", "relay"]


def test_warmup_wrap_is_idempotent(hindsight, fake_gateway, first_build):
    mod, calls = fake_gateway
    plugin, warmed = first_build
    assert plugin.patch_gateway_warmup() is True
    wrapped = mod._warm_turn_machinery_sync
    assert plugin.patch_gateway_warmup() is True
    assert mod._warm_turn_machinery_sync is wrapped
    mod._warm_turn_machinery_sync()
    assert calls == ["core"] and warmed == ["openai", "memory", "relay"]


def test_register_never_imports_the_gateway(hindsight, monkeypatch):
    """Dashboard, relay and CLI processes load plugins too: they must not pay the gateway import."""
    monkeypatch.delitem(sys.modules, "gateway.run", raising=False)
    plugin = _load_plugin()
    assert plugin.patch_gateway_warmup() is False
    assert "gateway.run" not in sys.modules


def test_a_failed_extra_warm_never_fails_the_core_warmup(hindsight, fake_gateway, monkeypatch, caplog):
    mod, calls = fake_gateway
    plugin = _load_plugin()

    def boom():
        raise RuntimeError("no client")

    monkeypatch.setattr(plugin, "_warm_openai", boom)
    monkeypatch.setattr(plugin, "_warm_memory_provider", boom)
    monkeypatch.setattr(plugin, "_warm_relay_hook", boom)
    plugin.patch_gateway_warmup()
    assert mod._warm_turn_machinery_sync() == 7
    assert calls == ["core"] and "first-build warm-up skipped" in caplog.text


def test_memory_warm_runs_the_configured_providers_availability_check(monkeypatch):
    plugin = _load_plugin()
    checked: list = []

    class Provider:
        def is_available(self):
            checked.append("is_available")
            return True

    loads: list = []

    def load(name, **kwargs):
        loads.append((name, kwargs))
        return Provider()

    monkeypatch.setattr(plugin, "_configured_memory_provider", lambda: "hindsight")
    monkeypatch.setattr("plugins.memory.load_memory_provider", load)
    plugin._warm_memory_provider()
    assert loads == [("hindsight", {"register_skills": False})] and checked == ["is_available"]


@pytest.mark.parametrize("name", ["", "builtin"])
def test_memory_warm_skips_core_providers(monkeypatch, name):
    plugin = _load_plugin()
    monkeypatch.setattr(plugin, "_configured_memory_provider", lambda: name)
    monkeypatch.setattr("plugins.memory.load_memory_provider",
                        lambda *a, **k: pytest.fail("core provider has nothing to warm"))
    plugin._warm_memory_provider()


def test_openai_warm_fills_the_lazy_client_class():
    from agent import process_bootstrap

    plugin = _load_plugin()
    plugin._warm_openai()
    assert process_bootstrap._OPENAI_CLS_CACHE is not None and "openai" in sys.modules


def _record_imports(plugin, monkeypatch) -> list:
    imported: list = []
    monkeypatch.setattr(plugin.importlib, "import_module", imported.append)
    return imported


def test_relay_warm_imports_what_the_relay_turn_hook_imports(monkeypatch):
    """HERMES-178: hermes-relay's ``pre_llm_call`` hook imports the TUI gateway server (~0.8 s, once)."""
    plugin = _load_plugin()
    monkeypatch.setitem(sys.modules, "hermes_plugins.hermes_relay", types.ModuleType("hermes_plugins.hermes_relay"))
    imported = _record_imports(plugin, monkeypatch)
    plugin._warm_relay_hook()
    assert imported == ["tui_gateway.server"]


def test_relay_warm_is_skipped_without_the_relay(monkeypatch):
    plugin = _load_plugin()
    monkeypatch.delitem(sys.modules, "hermes_plugins.hermes_relay", raising=False)
    imported = _record_imports(plugin, monkeypatch)
    plugin._warm_relay_hook()
    assert imported == []


def test_gateway_startup_still_calls_the_warmup_through_the_module():
    """The wrap only reaches startup while it looks the function up on ``gateway.run`` at call time."""
    import inspect

    import gateway.run as gateway_run
    from gateway.run_startup import GatewayStartupMixin

    assert callable(gateway_run._warm_turn_machinery_sync)
    src = inspect.getsource(GatewayStartupMixin._warm_turn_prerequisites)
    assert "from gateway.run import _warm_turn_machinery_sync" in src
