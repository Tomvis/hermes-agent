"""h5-mcp-args (HERMES-83): blank optional MCP args are dropped for servers with
``mcp_servers.<name>.drop_empty_args``, through real plugin discovery and the tool_request chain."""

from __future__ import annotations

import json
import logging
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest

import hermes_yaml as yaml

_ROOT = Path(__file__).resolve().parents[2]
_PLUGIN_DIR = _ROOT / "plugins" / "h5-mcp-args"
PLUGIN = "h5-mcp-args"

_HA_SCHEMA = {"type": "object", "properties": {
    "name": {"type": "string"}, "area": {"type": "string"}, "floor": {"type": "string"},
    "domain": {"type": "array", "items": {"type": "string"}},
    "device_class": {"type": "array", "items": {"type": "string"}},
    "brightness": {"type": "integer"}, "note": {"type": "string"},
}, "required": ["note"]}
_SENT = {"name": "Living Room Lights", "area": "", "floor": "", "domain": ["light"],
         "device_class": [], "brightness": 0, "note": ""}
_TRIMMED = {"name": "Living Room Lights", "domain": ["light"], "brightness": 0, "note": ""}


def _home(tmp_path: Path, config: dict) -> Path:
    home = tmp_path / "hermes-home"
    home.mkdir(exist_ok=True)
    (home / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    return home


def _discover(tmp_path, monkeypatch, config: dict, *, real_bundled: bool = False):
    from hermes_cli import plugins

    home = _home(tmp_path, config)
    monkeypatch.setenv("HERMES_HOME", str(home))
    if real_bundled:
        monkeypatch.delenv("HERMES_BUNDLED_PLUGINS", raising=False)
    else:
        bundled = tmp_path / "bundled"
        bundled.mkdir(exist_ok=True)
        shutil.copytree(_PLUGIN_DIR, bundled / PLUGIN, ignore=shutil.ignore_patterns("__pycache__"),
                        dirs_exist_ok=True)
        monkeypatch.setenv("HERMES_BUNDLED_PLUGINS", str(bundled))
    plugins._reset_plugin_managers_for_tests()
    plugins.discover_plugins(force=True)
    return plugins.get_plugin_manager()


_CONFIG = {"plugins": {"enabled": [PLUGIN]},
           "mcp_servers": {"home_assistant": {"url": "http://ha.invalid/mcp", "drop_empty_args": True}}}


@pytest.fixture
def manager(tmp_path, monkeypatch):
    from hermes_cli import plugins

    mgr = _discover(tmp_path, monkeypatch, _CONFIG)
    yield mgr
    plugins._reset_plugin_managers_for_tests()


@pytest.fixture
def module(manager):
    return manager._plugins[PLUGIN].module


def _mcp_tool(schema_attr: str = "inputSchema", schema: dict | None = None, name: str = "HassTurnOff"):
    return SimpleNamespace(name=name, description="", annotations=None, **{schema_attr: schema or _HA_SCHEMA})


@pytest.fixture
def ha_tool():
    """Register a fake HA MCP tool (converted the way MCP registration converts it); yields
    ``(name, calls)`` where ``calls`` records the args the handler received."""
    from tools.mcp.schema import _convert_mcp_schema
    from tools.registry import registry

    made: list[str] = []
    calls: list[dict] = []

    def make(schema_attr: str = "inputSchema", server: str = "home_assistant", schema: dict | None = None):
        converted = _convert_mcp_schema(server, _mcp_tool(schema_attr, schema))
        registry.register(name=converted["name"], toolset=f"mcp-{server}", schema=converted,
                          handler=lambda args, **_kw: (calls.append(args), json.dumps({"ok": True}))[1])
        made.append(converted["name"])
        return converted["name"]

    yield make, calls
    for name in made:
        registry.deregister(name)


def _apply(name: str, args: dict) -> dict:
    from hermes_cli.middleware import apply_tool_request_middleware

    return apply_tool_request_middleware(name, args).payload


def _flag(module, monkeypatch, value, server: str = "home_assistant"):
    entry = {"url": "http://x"} if value is _ABSENT else {"url": "http://x", "drop_empty_args": value}
    monkeypatch.setattr(module, "load_config_readonly", lambda: {"mcp_servers": {server: entry}})


_ABSENT = object()


# ── loading ──────────────────────────────────────────────────────────────────────────────────


def test_loads_as_bundled_standalone_with_only_tool_request_middleware(manager):
    [row] = [p for p in manager.list_plugins() if p["name"] == PLUGIN]
    assert row["enabled"] is True and not row.get("error"), row
    loaded = manager._plugins[PLUGIN]
    assert loaded.manifest.kind == "standalone" and loaded.manifest.source == "bundled"
    assert manager.has_middleware("tool_request")
    assert sorted(loaded.middleware_registered) == ["tool_request"]
    assert not loaded.tools_registered and not loaded.hooks_registered and not loaded.commands_registered


def test_discovered_from_the_repo_plugins_dir(tmp_path, monkeypatch):
    """The image ships the checkout at /opt/hermes, so the bundled dir is <root>/plugins."""
    from hermes_cli import plugins

    try:
        mgr = _discover(tmp_path, monkeypatch, _CONFIG, real_bundled=True)
        [row] = [p for p in mgr.list_plugins() if p["name"] == PLUGIN]
        assert row["enabled"] is True and not row.get("error"), row
        assert Path(mgr._plugins[PLUGIN].manifest.path).resolve() == _PLUGIN_DIR.resolve()
    finally:
        plugins._reset_plugin_managers_for_tests()


def test_not_loaded_unless_enabled(tmp_path, monkeypatch):
    from hermes_cli import plugins

    try:
        mgr = _discover(tmp_path, monkeypatch, {"mcp_servers": _CONFIG["mcp_servers"]})
        assert PLUGIN not in mgr._plugins or mgr._plugins[PLUGIN].module is None
        assert not mgr.has_middleware("tool_request")
    finally:
        plugins._reset_plugin_managers_for_tests()


def test_enabled_and_disabled_does_not_load(tmp_path, monkeypatch):
    from hermes_cli import plugins

    try:
        mgr = _discover(tmp_path, monkeypatch, {**_CONFIG, "plugins": {"enabled": [PLUGIN], "disabled": [PLUGIN]}})
        assert not mgr.has_middleware("tool_request")
    finally:
        plugins._reset_plugin_managers_for_tests()


def test_only_published_plugin_api_imports():
    from hermes_cli.plugin_validate_private_imports import private_import_findings

    assert private_import_findings(_PLUGIN_DIR) == []


# ── the drop ────────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("schema_attr", ["inputSchema", "input_schema"])  # cache stand-in / live mcp>=2.0 Tool
def test_fork_vector_is_trimmed(manager, ha_tool, schema_attr):
    make, _calls = ha_tool
    name = make(schema_attr)

    assert _apply(name, dict(_SENT)) == _TRIMMED


def test_reads_the_real_config_file(manager, ha_tool):
    """No monkeypatch: the flag comes from the temp home's config.yaml."""
    make, _calls = ha_tool
    assert _apply(make(), dict(_SENT)) == _TRIMMED


@pytest.mark.parametrize("value", [_ABSENT, False, "off", 0, None])
def test_flag_off_leaves_args_unchanged(manager, module, ha_tool, monkeypatch, value):
    make, _calls = ha_tool
    name = make()
    _flag(module, monkeypatch, value)

    assert _apply(name, dict(_SENT)) == _SENT


def test_garbage_flag_is_off_and_warns_once(manager, module, ha_tool, monkeypatch, caplog):
    make, _calls = ha_tool
    name = make()
    _flag(module, monkeypatch, "garbage")
    module._WARNED.clear()

    with caplog.at_level(logging.WARNING):
        assert _apply(name, dict(_SENT)) == _SENT
        assert _apply(name, dict(_SENT)) == _SENT
    assert len([r for r in caplog.records if "drop_empty_args='garbage'" in r.getMessage()]) == 1


@pytest.mark.parametrize("value", ["yes", 1, "TRUE ", True, "on"])
def test_flag_on_drops(manager, module, ha_tool, monkeypatch, value):
    make, _calls = ha_tool
    name = make()
    _flag(module, monkeypatch, value)

    assert _apply(name, dict(_SENT)) == _TRIMMED


def test_drop_is_logged(manager, ha_tool, caplog):
    make, _calls = ha_tool
    name = make()
    with caplog.at_level(logging.INFO):
        _apply(name, dict(_SENT))
    assert any(r.getMessage() == f"h5-mcp-args: dropped ['area', 'device_class', 'floor'] from {name}"
               for r in caplog.records)


def test_non_mcp_tool_is_untouched(manager):
    from tools.registry import registry

    registry.register(name="h5_plain", toolset="mcp-home_assistant", schema={
        "name": "h5_plain", "description": "", "parameters": _HA_SCHEMA}, handler=lambda a, **k: "{}")
    try:
        assert _apply("h5_plain", dict(_SENT)) == _SENT
    finally:
        registry.deregister("h5_plain")


def test_server_without_the_flag_is_untouched(manager, ha_tool):
    make, _calls = ha_tool
    name = make(server="other")

    assert _apply(name, dict(_SENT)) == _SENT


def test_unknown_tool_without_memo_is_untouched(manager, module):
    module._MEMO.pop("mcp__home_assistant__Nope", None)
    assert _apply("mcp__home_assistant__Nope", dict(_SENT)) == _SENT


@pytest.mark.parametrize("args", [{}, None, "x", ["a"]])
def test_non_dict_or_empty_args_return_none(module, args):
    assert module.drop_blank_optionals("mcp__home_assistant__HassTurnOff", args) is None


def test_memo_keeps_dropping_after_the_tool_is_parked(manager, module, ha_tool):
    from tools.registry import registry

    make, _calls = ha_tool
    name = make()
    assert _apply(name, dict(_SENT)) == _TRIMMED
    registry.deregister(name)

    assert registry.get_toolset_for_tool(name) is None
    assert _apply(name, dict(_SENT)) == _TRIMMED


def test_non_list_required_makes_every_property_optional(manager, ha_tool):
    make, _calls = ha_tool
    name = make(schema={**_HA_SCHEMA, "required": "note"})

    assert _apply(name, dict(_SENT)) == {"name": "Living Room Lights", "domain": ["light"], "brightness": 0}


def test_optional_args_edges(module):
    assert module.optional_args({"properties": None}) is None
    assert module.optional_args({}) is None
    assert module.optional_args({"properties": {"a": {}, "b": {}}, "required": ["a"]}) == {"b"}
    assert module.optional_args({"properties": {"a": {}}, "required": "a"}) == {"a"}


def test_no_properties_means_no_drop(manager, module, monkeypatch):
    from tools.registry import registry

    registry.register(name="mcp__home_assistant__Bare", toolset="mcp-home_assistant", schema={
        "name": "mcp__home_assistant__Bare", "description": "", "parameters": {"type": "object"}},
        handler=lambda a, **k: "{}")
    module._MEMO.pop("mcp__home_assistant__Bare", None)
    try:
        assert module.drop_blank_optionals("mcp__home_assistant__Bare", {"a": ""}) is None
    finally:
        registry.deregister("mcp__home_assistant__Bare")


def test_non_blank_values_and_unknown_keys_are_kept(manager, ha_tool):
    make, _calls = ha_tool
    name = make()
    args = {"name": " ", "area": [""], "floor": {"x": None}, "brightness": False, "domain": 0,
            "unknown": "", "note": ""}
    before = json.loads(json.dumps(args))

    assert _apply(name, args) == args
    assert args == before


def test_input_dict_is_not_mutated(module, manager, ha_tool):
    make, _calls = ha_tool
    name = make()
    args = dict(_SENT)

    out = module.drop_blank_optionals(name, args)

    assert out == {"args": _TRIMMED, "source": "h5-mcp-args"} and args == _SENT


# ── end to end ──────────────────────────────────────────────────────────────────────────────


def test_handle_function_call_dispatches_trimmed_args(manager, ha_tool):
    from tools import calls as call_path

    make, calls = ha_tool
    name = make()

    call_path.handle_function_call(name, dict(_SENT), task_id="t1", session_id="s1", tool_call_id="c1",
                                   turn_id="u1")

    assert calls == [_TRIMMED]


def test_agent_tool_execution_dispatches_trimmed_args(manager, ha_tool, monkeypatch):
    """The agent loop path (copied from test_plugins_middleware_chain)."""
    from agent import relay_tools, tool_executor

    make, _calls = ha_tool
    name = make()
    dispatched = []
    monkeypatch.setattr(relay_tools, "execute", lambda _n, args, callback, **_k: (callback(args), args))
    monkeypatch.setattr(tool_executor, "_dispatch_authorized_once",
                        lambda _agent, _state, ref, **_k: dispatched.append(ref.args))

    tool_executor._run_agent_tool_execution_middleware(
        SimpleNamespace(session_id="s1"), function_name=name, function_args=dict(_SENT),
        effective_task_id="t1", tool_call_id="c1", execute=None,
    )

    assert dispatched == [_TRIMMED]


# ── coercion parity with the core patch (blank is judged after schema coercion) ───────────────

_CURSOR_SCHEMA = {**_HA_SCHEMA, "properties": {
    **_HA_SCHEMA["properties"], "cursor": {"anyOf": [{"type": "string"}, {"type": "null"}], "default": None}}}
# raw model args -> what the server receives (core h5: coerce, then drop blank optionals)
_COERCED_CASES = [
    ({"name": "x", "note": "", "domain": "[]"}, {"name": "x", "note": ""}),
    ({"name": "x", "note": "", "cursor": "null"}, {"name": "x", "note": ""}),
    ({"name": "x", "note": "", "device_class": ""}, {"name": "x", "note": "", "device_class": [""]}),
    ({"name": "x", "note": "", "floor": "{}", "domain": "[\"light\"]"}, {"name": "x", "note": "", "floor": "{}",
                                                                         "domain": ["light"]}),
]


@pytest.mark.parametrize(("sent", "received"), _COERCED_CASES)
def test_agent_loop_judges_blanks_after_coercion(manager, ha_tool, monkeypatch, sent, received):
    """Agent loop: middleware on raw args, then the real handle_function_call coerces and dispatches."""
    from agent import relay_tools, tool_executor
    from tools import calls as call_path

    make, calls = ha_tool
    name = make(schema=_CURSOR_SCHEMA)
    monkeypatch.setattr(relay_tools, "execute", lambda _n, args, callback, **_k: (callback(args), args))
    monkeypatch.setattr(tool_executor, "_dispatch_authorized_once", lambda _agent, _state, ref, **_k:
                        call_path.handle_function_call(name, ref.args, task_id="t1", session_id="s1",
                                                       tool_call_id="c1", turn_id="u1", skip_pre_tool_call_hook=True,
                                                       skip_tool_request_middleware=True))

    tool_executor._run_agent_tool_execution_middleware(
        SimpleNamespace(session_id="s1"), function_name=name, function_args=dict(sent),
        effective_task_id="t1", tool_call_id="c1", execute=None,
    )

    assert calls == [received]


@pytest.mark.parametrize(("sent", "received"), _COERCED_CASES)
def test_direct_call_judges_blanks_after_coercion(manager, ha_tool, sent, received):
    from tools import calls as call_path

    make, calls = ha_tool
    name = make(schema=_CURSOR_SCHEMA)

    call_path.handle_function_call(name, dict(sent), task_id="t1", session_id="s1", tool_call_id="c1", turn_id="u1")

    assert calls == [received]


def test_dropped_keys_keep_raw_values_for_the_rest(module, manager, ha_tool):
    """Only keys are removed; kept values stay raw so dispatch coerces them exactly once."""
    make, _calls = ha_tool
    name = make(schema=_CURSOR_SCHEMA)
    args = {"name": "x", "note": "", "domain": "[\"light\"]", "cursor": "null", "brightness": "3"}

    out = module.drop_blank_optionals(name, args)

    assert out == {"args": {"name": "x", "note": "", "domain": "[\"light\"]", "brightness": "3"},
                   "source": "h5-mcp-args"}
    assert args["cursor"] == "null"


def test_coercion_import_tripwire(module):
    """The computed import must resolve to core's dispatch coercion, not the raw-args fallback."""
    from tools.arg_coercion import coerce_tool_args

    assert module._COERCION_MODULE == "tools.arg_coercion"
    assert module._coerce is coerce_tool_args


def test_coercion_failure_judges_raw_args(module, manager, ha_tool, monkeypatch):
    make, _calls = ha_tool
    name = make()
    monkeypatch.setattr(module, "_coerce", lambda *_a: (_ for _ in ()).throw(RuntimeError("boom")))

    assert module.drop_blank_optionals(name, dict(_SENT)) == {"args": _TRIMMED, "source": "h5-mcp-args"}


def test_manifest_passes_the_plugin_validator():
    from hermes_cli.plugin_validate import validate_plugin_dir

    report = validate_plugin_dir(_PLUGIN_DIR).to_dict()
    assert report["ok"], [c for c in report["checks"] if not c["ok"]]
