"""h5-tom (HERMES-83): render_mermaid (Mermaid -> PNG via Kroki), its media delivery, and /recap,
as a bundled plugin loaded through real discovery."""

from __future__ import annotations

import importlib.machinery
import importlib.util
import json
import logging
import shutil
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

import hermes_yaml as yaml
from hermes_constants import get_hermes_home

_ROOT = Path(__file__).resolve().parents[2]
_PLUGIN_DIR = _ROOT / "plugins" / "h5-tom"
PLUGIN = "h5-tom"
PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 64


# ── diagram.py: the 17 cases of the fork's tests/tools/test_diagram_tool.py ────────────────────


class _Kroki:
    """A tiny local stand-in for Kroki: records requests, answers with a scripted response."""

    def __init__(self):
        self.requests = []
        self.status, self.body, self.headers = 200, PNG, {"Content-Type": "image/png"}
        self.release = threading.Event()
        self.hang = False
        kroki = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                length = int(self.headers.get("Content-Length") or 0)
                kroki.requests.append((self.path, dict(self.headers), self.rfile.read(length).decode()))
                if kroki.hang:
                    kroki.release.wait(10)
                    return
                self.send_response(kroki.status)
                for key, value in kroki.headers.items():
                    self.send_header(key, value)
                self.send_header("Content-Length", str(len(kroki.body)))
                self.end_headers()
                self.wfile.write(kroki.body)

            def log_message(self, *args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True).start()

    def close(self):
        self.release.set()
        self.server.shutdown()
        self.server.server_close()


def _configure(url, extra: dict | None = None):
    home = get_hermes_home()
    home.mkdir(parents=True, exist_ok=True)
    (home / "config.yaml").write_text(yaml.safe_dump({"diagram": {"render_url": url}, **(extra or {})}))


@pytest.fixture(scope="module")
def diagram():
    spec = importlib.util.spec_from_file_location("h5_tom_diagram_under_test", _PLUGIN_DIR / "diagram.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def kroki():
    server = _Kroki()
    _configure(server.url)
    yield server
    server.close()


def _diagram_dir() -> Path:
    return get_hermes_home() / "cache" / "generated" / "diagrams"


@pytest.fixture
def render(diagram):
    def _render(**args):
        return json.loads(diagram.render_mermaid(args.get("source"), args.get("title")))
    return _render


def test_renders_png_and_returns_media_tag(kroki, render):
    out = render(source="graph TD\n  A --> B", title="Hermes flow")

    assert out["success"] is True
    path = Path(out["path"])
    assert path.parent == _diagram_dir() and path.suffix == ".png"
    assert path.read_bytes() == PNG
    assert out["media"] == f"MEDIA:{path}"
    assert path.name.startswith("hermes-flow_")
    assert [p.name for p in _diagram_dir().iterdir()] == [path.name]  # no temp file left behind
    ((req_path, headers, body),) = kroki.requests
    assert req_path == "/mermaid/png"
    assert headers["Content-Type"].startswith("text/plain")
    # Kroki sends a syntax error as a text body only when text/plain comes first in Accept.
    assert headers["Accept"].startswith("text/plain")
    assert headers["User-Agent"].startswith("Mozilla/5.0") and "Chrome/" in headers["User-Agent"]
    assert body == "graph TD\n  A --> B"


def test_strips_a_mermaid_code_fence(kroki, render):
    render(source="```mermaid\ngraph LR\n  a --> b\n```")

    assert kroki.requests[0][2] == "graph LR\n  a --> b"


def test_title_cannot_steer_the_path(kroki, render):
    out = render(source="graph LR; a-->b", title="../../etc/passwd")

    path = Path(out["path"])
    assert path.parent == _diagram_dir()
    assert ".." not in path.name and "/" not in path.name


@pytest.mark.parametrize("source", ["", "   \n", None, 42])
def test_rejects_empty_or_non_text_source(kroki, render, source):
    out = render(source=source)

    assert "error" in out
    assert kroki.requests == []


def test_rejects_oversized_source_without_a_request(kroki, render, diagram, monkeypatch):
    monkeypatch.setattr(diagram, "MAX_SOURCE_CHARS", 100)
    out = render(source="graph TD\n" + "  a --> b\n" * 50)

    assert "error" in out and "100" in out["error"]
    assert kroki.requests == []


def test_kroki_error_is_returned_so_the_model_can_fix_the_syntax(kroki, render):
    kroki.status, kroki.headers = 400, {"Content-Type": "text/plain"}
    kroki.body = b"Error 400: Parse error on line 2: unexpected token"

    out = render(source="graph TD\n  A -->")

    assert "error" in out and "Parse error on line 2" in out["error"]
    assert not _diagram_dir().exists() or not any(_diagram_dir().iterdir())


def test_an_error_image_body_never_reaches_the_model(kroki, render):
    kroki.status, kroki.body = 400, PNG

    out = render(source="graph TD\n  A -->")

    assert "error" in out and "HTTP 400" in out["error"]
    assert "PNG" not in out["error"] and "�" not in out["error"]


def test_oversized_png_is_refused_and_not_written(kroki, render, diagram, monkeypatch):
    monkeypatch.setattr(diagram, "MAX_PNG_BYTES", 32)
    out = render(source="graph TD; a-->b")

    assert "error" in out
    assert not _diagram_dir().exists() or not any(_diagram_dir().iterdir())


def test_non_png_response_is_refused(kroki, render):
    kroki.body = b"<svg/>"

    assert "error" in render(source="graph TD; a-->b")


def test_redirects_are_not_followed(kroki, render):
    kroki.status, kroki.body = 302, b""
    kroki.headers = {"Location": "http://169.254.169.254/latest/meta-data"}

    out = render(source="graph TD; a-->b")

    assert "error" in out
    assert len(kroki.requests) == 1


def test_times_out(kroki, render, diagram, monkeypatch):
    monkeypatch.setattr(diagram, "TIMEOUT_S", 0.5)
    kroki.hang = True

    assert "error" in render(source="graph TD; a-->b")


def test_unavailable_without_a_render_url(render, diagram):
    _configure("")
    assert diagram.check_requirements() is False
    assert "error" in render(source="graph TD; a-->b")


@pytest.mark.parametrize("url", ["file:///etc/passwd", "ftp://kroki:21", "kroki:8000", "http://"])
def test_only_http_render_urls_count(diagram, url):
    _configure(url)
    assert diagram.check_requirements() is False


def test_available_with_a_render_url(kroki, diagram):
    assert diagram.check_requirements() is True


def test_schema_takes_only_source_and_title(diagram):
    params = diagram.RENDER_MERMAID_SCHEMA["parameters"]
    assert set(params["properties"]) == {"source", "title"}
    assert params["required"] == ["source"]
    assert "Mermaid" in diagram.RENDER_MERMAID_SCHEMA["description"]


def test_schema_tells_the_model_to_quote_punctuated_labels(diagram):
    # 11-07: A[Hermes (tom)] cost a failed render before the model quoted it.
    assert 'A["Hermes (tom)"]' in diagram.RENDER_MERMAID_SCHEMA["description"]


def test_render_mermaid_is_in_no_core_bundle():
    from tools.toolsets import _HERMES_CORE_TOOLS, resolve_toolset

    assert "render_mermaid" not in _HERMES_CORE_TOOLS
    for bundle in ("hermes-cli", "hermes-api-server", "hermes-telegram"):
        assert "render_mermaid" not in resolve_toolset(bundle, include_registry=False)


# ── discovery and registration ──────────────────────────────────────────────────────────────


_TOM = {
    "plugins": {"enabled": [PLUGIN]},
    "platform_toolsets": {"telegram": ["web", "diagram"], "api_server": ["web"], "cron": ["web"]},
    "known_plugin_toolsets": {p: ["diagram"] for p in ("api_server", "cron", "telegram")},
}


def _discover(tmp_path, monkeypatch, config: dict, *, core: bool = False, real_bundled: bool = False):
    """Discover with only this plugin bundled; ``core`` fakes the fork's core render_mermaid."""
    from hermes_cli import plugins
    import tools.registry as core_tools

    home = get_hermes_home()
    home.mkdir(parents=True, exist_ok=True)
    (home / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    if real_bundled:
        monkeypatch.delenv("HERMES_BUNDLED_PLUGINS", raising=False)
    else:
        bundled = tmp_path / "bundled"
        shutil.copytree(_PLUGIN_DIR, bundled / PLUGIN, ignore=shutil.ignore_patterns("__pycache__"),
                        dirs_exist_ok=True)
        monkeypatch.setenv("HERMES_BUNDLED_PLUGINS", str(bundled))
    real_find_spec = importlib.util.find_spec

    def find_spec(name, *args, **kwargs):
        if name == "tools.diagram_tool":
            return importlib.machinery.ModuleSpec(name, None) if core else None
        return real_find_spec(name, *args, **kwargs)

    monkeypatch.setattr(importlib.util, "find_spec", find_spec)
    modules = tuple(m for m in core_tools._TOOL_MODULES if m != "tools.diagram_tool")
    monkeypatch.setattr(core_tools, "_TOOL_MODULES", (*modules, "tools.diagram_tool") if core else modules)
    plugins._reset_plugin_managers_for_tests()
    plugins.discover_plugins(force=True)
    return plugins.get_plugin_manager()


@pytest.fixture
def loaded(tmp_path, monkeypatch):
    from hermes_cli import plugins

    manager = _discover(tmp_path, monkeypatch, _TOM)
    yield manager
    plugins._reset_plugin_managers_for_tests()


def _media(manager):
    return manager._plugins[PLUGIN].module.media


def test_loads_with_the_exact_surface(loaded):
    [row] = [p for p in loaded.list_plugins() if p["name"] == PLUGIN]
    assert row["enabled"] is True and not row.get("error"), row
    plugin = loaded._plugins[PLUGIN]
    assert plugin.manifest.kind == "standalone" and plugin.manifest.source == "bundled"
    assert sorted(plugin.tools_registered) == ["render_mermaid", "whatsapp_send"]
    assert sorted(plugin.hooks_registered) == ["post_tool_call", "transform_llm_output"]
    assert sorted(plugin.commands_registered) == ["recap"]
    assert not plugin.middleware_registered


def test_discovered_from_the_repo_plugins_dir(tmp_path, monkeypatch):
    from hermes_cli import plugins

    try:
        manager = _discover(tmp_path, monkeypatch, _TOM, real_bundled=True)
        [row] = [p for p in manager.list_plugins() if p["name"] == PLUGIN]
        assert row["enabled"] is True and not row.get("error"), row
        assert Path(manager._plugins[PLUGIN].manifest.path).resolve() == _PLUGIN_DIR.resolve()
    finally:
        plugins._reset_plugin_managers_for_tests()


def test_not_loaded_unless_enabled(tmp_path, monkeypatch):
    from hermes_cli import plugins
    from tools.registry import registry

    try:
        manager = _discover(tmp_path, monkeypatch, {**_TOM, "plugins": {"enabled": []}})
        assert PLUGIN not in manager._plugins or manager._plugins[PLUGIN].module is None
        assert registry.get_entry("render_mermaid") is None
    finally:
        plugins._reset_plugin_managers_for_tests()


def test_render_mermaid_is_in_the_diagram_toolset(loaded):
    from tools.registry import registry

    entry = registry.get_entry("render_mermaid")
    assert entry is not None and entry.toolset == "diagram" and entry.emoji == "📊"
    assert registry.get_schema("render_mermaid")["parameters"]["required"] == ["source"]


def test_diagram_is_on_telegram_only_for_toms_config(loaded):
    from tools.toolsets import _get_platform_tools

    assert "diagram" in _get_platform_tools(_TOM, "telegram")
    for platform in ("api_server", "cron", "cli"):
        assert "diagram" not in _get_platform_tools(_TOM, platform), platform


def test_registered_tool_renders_through_the_registry(loaded, monkeypatch):
    from tools.registry import registry

    server = _Kroki()
    try:
        _configure(server.url, _TOM)
        out = json.loads(registry.dispatch("render_mermaid", {"source": "graph TD; a-->b", "title": "x"}))
    finally:
        server.close()
    assert out["success"] is True and Path(out["path"]).read_bytes() == PNG


def test_core_tool_present_means_no_plugin_tool_and_no_shadow_warning(tmp_path, monkeypatch, caplog):
    from hermes_cli import plugins

    try:
        with caplog.at_level(logging.INFO):
            manager = _discover(tmp_path, monkeypatch, _TOM, core=True)
        [row] = [p for p in manager.list_plugins() if p["name"] == PLUGIN]
        assert row["enabled"] is True and not row.get("error"), row
        plugin = manager._plugins[PLUGIN]
        assert plugin.tools_registered == ["whatsapp_send"]
        assert sorted(plugin.hooks_registered) == ["post_tool_call", "transform_llm_output"]
        assert sorted(plugin.commands_registered) == ["recap"]
        assert not [r for r in caplog.records if "shadow" in r.getMessage()]
        assert any("core render_mermaid present" in r.getMessage() for r in caplog.records)
    finally:
        plugins._reset_plugin_managers_for_tests()


def test_core_file_alone_does_not_count_as_core_tool(tmp_path, monkeypatch):
    """h5 since v0.23.6: tools/diagram_tool.py exists but is not in tools.registry._TOOL_MODULES."""
    from hermes_cli import plugins

    try:
        manager = _discover(tmp_path, monkeypatch, _TOM)
        init = manager._plugins[PLUGIN].module
        monkeypatch.setattr(importlib.util, "find_spec",
                            lambda name, *a, **k: importlib.machinery.ModuleSpec(name, None))
        assert init.core_diagram_registered() is False
    finally:
        plugins._reset_plugin_managers_for_tests()


def test_only_published_plugin_api_imports():
    from hermes_cli.plugin_validate_private_imports import private_import_findings

    assert private_import_findings(_PLUGIN_DIR) == []


# ── media ───────────────────────────────────────────────────────────────────────────────────


def _render_png(loaded) -> str:
    server = _Kroki()
    try:
        _configure(server.url, _TOM)
        return _media(loaded).diagram.render_mermaid("graph TD; a-->b", "t")
    finally:
        server.close()


def test_register_puts_render_mermaid_on_the_gateway_allowlist(tmp_path, monkeypatch, caplog):
    """Tripwire for the deliberate private coupling to gateway.run_media_append."""
    from gateway import run_media_append
    from hermes_cli import plugins

    names = set(run_media_append._AUTO_APPEND_MEDIA_TOOL_NAMES) - {"render_mermaid"}
    monkeypatch.setattr(run_media_append, "_AUTO_APPEND_MEDIA_TOOL_NAMES", names)
    try:
        with caplog.at_level(logging.INFO):
            manager = _discover(tmp_path, monkeypatch, _TOM)
        assert "render_mermaid" in run_media_append._AUTO_APPEND_MEDIA_TOOL_NAMES
        assert any(r.getMessage() == "h5-tom: media via allowlist" for r in caplog.records)
        result = _render_png(manager)
        path = json.loads(result)["path"]
        messages = [
            {"role": "assistant", "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "render_mermaid", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "c1", "content": result},
        ]
        tags, voice = run_media_append._collect_auto_append_media_tags(messages)
        assert tags == [f"MEDIA:{path}"] and voice is False
    finally:
        plugins._reset_plugin_managers_for_tests()


def test_allowlist_module_name_is_the_real_module(loaded):
    import gateway.run_media_append as real

    media = _media(loaded)
    assert importlib.import_module(media._MEDIA_APPEND_MODULE) is real
    assert isinstance(getattr(real, media._ALLOWLIST_ATTR), set)


@pytest.fixture
def fallback(loaded, monkeypatch):
    """Media with the allowlist gone (an upstream rename)."""
    media = _media(loaded)
    monkeypatch.setattr(media, "_ALLOWLIST_ATTR", "_renamed_upstream")
    media._PENDING.clear()
    yield media
    media._PENDING.clear()


def _post(media, result, session_id="s1", turn_id="t1"):
    media.on_post_tool_call(tool_name="render_mermaid", result=result, session_id=session_id, turn_id=turn_id,
                            args={}, task_id="x")


def test_fallback_appends_one_media_line_on_telegram(loaded, fallback):
    result = _render_png(loaded)
    path = json.loads(result)["path"]
    _post(fallback, result)

    out = fallback.on_transform_llm_output(response_text="Here it is.\n", session_id="s1", platform="telegram",
                                           turn_id="t1", model="m")

    assert out == f"Here it is.\nMEDIA:{path}"
    assert fallback.on_transform_llm_output(response_text="again", session_id="s1", platform="telegram",
                                            turn_id="t1") is None


def test_fallback_ignores_other_platforms_and_still_pops(loaded, fallback):
    _post(fallback, _render_png(loaded))

    assert fallback.on_transform_llm_output(response_text="x", session_id="s1", platform="api_server",
                                            turn_id="t1") is None
    assert fallback._PENDING == {}


def test_fallback_ignores_another_turn(loaded, fallback):
    _post(fallback, _render_png(loaded))

    assert fallback.on_transform_llm_output(response_text="x", session_id="s1", platform="telegram",
                                            turn_id="t2") is None


def test_fallback_skips_a_path_already_in_the_text(loaded, fallback):
    result = _render_png(loaded)
    _post(fallback, result)
    text = "See MEDIA:" + json.loads(result)["path"]

    assert fallback.on_transform_llm_output(response_text=text, session_id="s1", platform="telegram",
                                            turn_id="t1") is None


def test_fallback_drops_entries_after_the_ttl(loaded, fallback, monkeypatch):
    _post(fallback, _render_png(loaded))
    now = time.monotonic()
    monkeypatch.setattr(fallback.time, "monotonic", lambda: now + fallback._TTL_S + 1)

    assert fallback.on_transform_llm_output(response_text="x", session_id="s1", platform="telegram",
                                            turn_id="t1") is None


def test_fallback_skips_a_missing_file(loaded, fallback):
    result = _render_png(loaded)
    _post(fallback, result)
    Path(json.loads(result)["path"]).unlink()

    assert fallback.on_transform_llm_output(response_text="x", session_id="s1", platform="telegram",
                                            turn_id="t1") is None


def test_fallback_refuses_paths_outside_the_diagrams_cache(loaded, fallback, tmp_path):
    outside = tmp_path / "evil.png"
    outside.write_bytes(PNG)
    _post(fallback, json.dumps({"success": True, "path": str(outside)}))
    _post(fallback, json.dumps({"success": False, "error": "x"}))
    _post(fallback, "not json")

    assert fallback._PENDING == {}


def test_allowlist_mode_stores_nothing_and_transform_returns_none(loaded):
    media = _media(loaded)
    media._PENDING.clear()
    _post(media, _render_png(loaded))

    assert media._PENDING == {}
    assert media.on_transform_llm_output(response_text="x", session_id="s1", platform="telegram",
                                         turn_id="t1") is None


def test_transform_logs_once_per_platform(loaded, caplog):
    media = _media(loaded)
    media._FIRED.clear()
    with caplog.at_level(logging.INFO):
        for platform in ("telegram", "telegram", "api_server"):
            media.on_transform_llm_output(response_text="x", session_id="s", platform=platform, turn_id="t")
    fired = [r.getMessage() for r in caplog.records if "transform_llm_output fired" in r.getMessage()]
    assert fired == ["h5-tom: transform_llm_output fired (platform=telegram)",
                     "h5-tom: transform_llm_output fired (platform=api_server)"]


# ── /recap ──────────────────────────────────────────────────────────────────────────────────


@pytest.fixture
def recap(loaded):
    return loaded._plugins[PLUGIN].module.recap


_HISTORY = [
    {"role": "user", "content": "old question"},
    {"role": "assistant", "content": "old answer"},
    {"role": "user", "content": "turn on the salon light"},
    {"role": "assistant", "content": "", "tool_calls": [{"id": "1"}]},
    {"role": "tool", "content": "{\"ok\": true}"},
    {"role": "assistant", "content": [{"type": "text", "text": "Done, the light is on."}]},
]


def test_tail_shows_recent_texts_without_tool_traffic(recap):
    assert recap.tail(_HISTORY, turns=2) == "👤 turn on the salon light\n\n🤖 Done, the light is on."
    long = recap.tail([{"role": "assistant", "content": "x" * 900}])
    assert len(long) == len("🤖 ") + 400 and long.endswith("…")


def test_tail_caps_lines_and_budget(recap):
    many = [{"role": "user", "content": f"q{i}"} for i in range(10)]
    assert recap.tail(many).count("👤") == 6
    big = [{"role": "assistant", "content": "y" * 400} for _ in range(10)]
    out = recap.tail(big)
    assert sum(len(line) for line in out.split("\n\n")) <= 2500
    assert out.count("🤖") == 6  # 6 x 403 = 2418 fits the budget
    huge = [{"role": "user", "content": "z" * 200} for _ in range(30)]
    assert recap.tail(huge, turns=20).count("👤") == 12  # 12 x 202 = 2424; a 13th line breaks 2500


def test_recap_reads_the_real_state_db(recap):
    from persistence_assembly import open_persistence, profile_scope
    from tests.fixtures.storage_seed import seed_messages, seed_session

    store = open_persistence(profile_scope(home=get_hermes_home()))
    try:
        seed_session(store, "sess-1", "telegram")
        seed_messages(store, "sess-1", *_HISTORY)
        seed_session(store, "sess-empty", "telegram")
    finally:
        store.close()

    assert recap.recap_command("2", session_id="sess-1") == "👤 turn on the salon light\n\n🤖 Done, the light is on."
    assert recap.recap_command("", session_id="sess-1").startswith("👤 old question")
    assert recap.recap_command("0", session_id="sess-1") == "🤖 Done, the light is on."  # clamped to 1
    assert recap.recap_command("999", session_id="sess-1").count("\n\n") == 3  # clamped to 20: all 4 texts
    assert recap.recap_command("abc", session_id="sess-1").startswith("👤 old question")  # default 6
    assert recap.recap_command("", session_id="sess-empty") == "Nothing to recap yet."


def test_recap_follows_compression_to_the_live_tip(recap):
    from persistence_assembly import open_persistence, profile_scope
    from tests.fixtures.storage_seed import seed_messages, seed_session

    store = open_persistence(profile_scope(home=get_hermes_home()))
    try:
        seed_session(store, "root", "telegram")
        seed_messages(store, "root", {"role": "user", "content": "before compression"})
        store.sessions.end("root", "compression")
        seed_session(store, "child", "telegram", parent_session_id="root")
        seed_messages(store, "child", {"role": "user", "content": "after compression"})
    finally:
        store.close()

    assert recap.recap_command("", session_id="root") == "👤 after compression"


def test_recap_caps_at_max_turns(recap):
    from persistence_assembly import open_persistence, profile_scope
    from tests.fixtures.storage_seed import seed_messages, seed_session

    store = open_persistence(profile_scope(home=get_hermes_home()))
    try:
        seed_session(store, "long", "telegram")
        seed_messages(store, "long", *({"role": "user", "content": f"m{i:02d}"} for i in range(25)))
    finally:
        store.close()

    lines = recap.recap_command("999", session_id="long").split("\n\n")
    assert recap.MAX_TURNS == 20
    assert lines == [f"👤 m{i:02d}" for i in range(5, 25)]


def test_manifest_passes_the_plugin_validator():
    from hermes_cli.plugin_validate import validate_plugin_dir

    report = validate_plugin_dir(_PLUGIN_DIR).to_dict()
    assert report["ok"], [c for c in report["checks"] if not c["ok"]]


def test_recap_without_a_session(recap):
    assert recap.recap_command("") == "No active session."


def test_recap_command_dispatches_through_the_plugin_registry(loaded):
    from hermes_cli.plugin_command_dispatch import invoke_plugin_command
    from hermes_cli.plugins import get_plugin_command_handler, get_plugin_commands

    assert get_plugin_commands()["recap"]["description"] == "Show the last messages of this chat"
    handler = get_plugin_command_handler("recap")
    assert invoke_plugin_command(handler, "", source=None, session_id="", session_key="k",
                                 platform="telegram") == "No active session."


def test_recap_is_not_a_builtin_command():
    from hermes_cli.commands import resolve_command

    assert resolve_command("recap") is None



# ── whatsapp_send (HERMES-180) ──────────────────────────────────────────────────────────────


@pytest.fixture
def wa_send(loaded, monkeypatch):
    """The plugin's whatsapp module with the core sender stubbed; returns (module, calls)."""
    from gateway.outbound import send

    calls = []

    def fake(args, **kw):
        calls.append(args)
        return json.dumps({"success": True, "message_id": "m1", "mirrored": True})

    monkeypatch.setattr(send, "send_message_tool", fake)
    return loaded._plugins[PLUGIN].module.whatsapp, calls


def test_whatsapp_send_is_in_the_whatsapp_toolset(loaded):
    from tools.registry import registry

    entry = registry.get_entry("whatsapp_send")
    assert entry is not None and entry.toolset == "whatsapp"
    assert registry.get_schema("whatsapp_send")["parameters"]["required"] == ["to", "message"]


def test_whatsapp_send_needs_whatsapp_enabled(loaded, monkeypatch):
    whatsapp = loaded._plugins[PLUGIN].module.whatsapp
    monkeypatch.delenv("WHATSAPP_ENABLED", raising=False)
    assert whatsapp.check_requirements() is False
    monkeypatch.setenv("WHATSAPP_ENABLED", "false")
    assert whatsapp.check_requirements() is False
    monkeypatch.setenv("WHATSAPP_ENABLED", "true")
    assert whatsapp.check_requirements() is True


def test_whatsapp_send_targets_exactly_the_number(wa_send):
    whatsapp, calls = wa_send
    out = json.loads(whatsapp.whatsapp_send("+972 50-123-4567", "שלום, on my way"))
    assert calls == [{"target": "whatsapp:+972501234567", "message": "שלום, on my way"}]
    assert out == {"success": True, "message_id": "m1", "to": "+972501234567"}


@pytest.mark.parametrize(
    "to",
    ["972501234567", "0501234567", "+0501234567", "+123", "120363001234567890@g.us", "whatsapp", "", None, 972501234567],
)
def test_whatsapp_send_refuses_anything_but_one_number(wa_send, to):
    whatsapp, calls = wa_send
    assert "error" in json.loads(whatsapp.whatsapp_send(to, "hi"))
    assert calls == []


@pytest.mark.parametrize("message", ["", "   ", None, "x" * 4001, "see MEDIA:/opt/data/.env", "a [[as_document]]"])
def test_whatsapp_send_refuses_empty_long_or_attachment_text(wa_send, message):
    whatsapp, calls = wa_send
    assert "error" in json.loads(whatsapp.whatsapp_send("+972501234567", message))
    assert calls == []


def test_whatsapp_send_reports_an_unparseable_result_as_unclear(wa_send, monkeypatch):
    from gateway.outbound import send

    whatsapp, _ = wa_send
    monkeypatch.setattr(send, "send_message_tool", lambda args, **kw: "not json")
    assert "may or may not" in json.loads(whatsapp.whatsapp_send("+972501234567", "hi"))["error"]


def test_whatsapp_send_module_name_is_the_real_sender(loaded):
    from gateway.outbound import send

    whatsapp = loaded._plugins[PLUGIN].module.whatsapp
    assert whatsapp.SEND_MODULE == send.__name__ and callable(getattr(send, whatsapp.SEND_ATTR))


def test_whatsapp_send_dispatches_through_the_registry(wa_send):
    from tools.registry import registry

    _, calls = wa_send
    out = json.loads(registry.dispatch("whatsapp_send", {"to": "+972501234567", "message": "hi"}))
    assert out["success"] is True and calls[0]["target"] == "whatsapp:+972501234567"
