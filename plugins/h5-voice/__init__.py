"""h5-voice (REQ-4): a Home Assistant session's first turn does not wait on Hindsight recall.

The vendored Hindsight plugin starts a session's first recall on its first turn and joins it for up
to ``_PREFETCH_JOIN_SECONDS`` (3 s). Recall on .101 takes 2.2-3.5 s (CPU rerank), so every HA voice
first turn paid ~3 s before the model call and rarely got memory for it (HERMES-76 §7). For sessions
the identity adapter names ``ha-*``, this starts that recall in the background and returns at once;
the result reaches turn 2, exactly as a recall that missed the join already did. Every other session,
and every later turn, keeps the stock behaviour.

HERMES-174: the first agent build in a gateway process also imported ``openai`` (~1.1 s) and the memory
provider's client (``hindsight_client``, ~2 s of pydantic schema building) on the turn's hot path, so
the first HA turn after every restart waited ~3 s more than any later one. The gateway's boot warm-up
(``gateway.run._warm_turn_machinery_sync``, run before the inbound gate opens) is wrapped to import both.

HERMES-178: hermes-relay's ``pre_llm_call`` hook imports ``tui_gateway.server`` (~940 pydantic models,
~0.8 s) on the first turn of every process. The same warm-up imports it when the relay is loaded.

Patched at runtime so neither core nor the vendored plugin (``scripts/h5_vendored_hindsight.py``
keeps it byte-equal to the catalog pin) is edited. If a re-vendor renames what this relies on, the
patch is skipped with a warning and ``tests/plugins/test_h5_voice.py`` fails.
"""

from __future__ import annotations

import functools
import importlib
import logging
import sys

logger = logging.getLogger(__name__)

# Session ids the hermes identity adapter gives Home Assistant conversations (Assist, Nest phrases).
NO_WAIT_PREFIXES = ("ha-",)
# Provider internals the wrapper uses; checked on an instance before patching.
REQUIRED_ATTRS = ("prefetch", "queue_prefetch", "_finish_prefetch", "_recall_disabled",
                  "_recall_sync", "_prefetch_queued", "_session_id")
_PROVIDER_MODULE = "plugins.memory.hindsight"
_MARK = "__h5_voice__"
_GATEWAY_MODULE = "gateway.run"
_GATEWAY_WARMUP = "_warm_turn_machinery_sync"
_RELAY_MODULE = "hermes_plugins.hermes_relay"
_RELAY_HOOK_IMPORT = "tui_gateway.server"


def _no_wait(session_id: str) -> bool:
    return bool(session_id) and session_id.startswith(NO_WAIT_PREFIXES)


def _wrap(original):
    @functools.wraps(original)
    def prefetch(self, query: str, *, session_id: str = "") -> str:
        sid = session_id or self._session_id
        if self._recall_sync or self._prefetch_queued or not _no_wait(sid):
            return original(self, query, session_id=session_id)
        if self._recall_disabled():
            return self._finish_prefetch("", 0)
        # First turn of an HA session: start its recall, don't join it. A turn without memory beats
        # ~3 s of silence on a speaker; the recall lands for turn 2 (or is superseded by the post-turn
        # warm-up, which recalls the same message).
        self.queue_prefetch(query, session_id=session_id)
        logger.info("h5-voice: first turn of %s goes without waiting for recall", sid)
        return self._finish_prefetch("", 0)

    setattr(prefetch, _MARK, True)
    return prefetch


def patch_hindsight() -> bool:
    """Wrap ``HindsightMemoryProvider.prefetch`` once; False (and unpatched) when it can't be done safely."""
    try:
        module = importlib.import_module(_PROVIDER_MODULE)
        cls = module.HindsightMemoryProvider
    except (ImportError, AttributeError) as exc:
        logger.warning("h5-voice: %s unavailable (%s); first turns keep the recall wait", _PROVIDER_MODULE, exc)
        return False
    if getattr(cls.prefetch, _MARK, False):
        return True
    try:
        probe = cls()
        missing = [name for name in REQUIRED_ATTRS if not hasattr(probe, name)]
    except Exception as exc:  # constructor changed shape
        missing = [f"constructor: {exc}"]
    if missing:
        logger.warning("h5-voice: Hindsight provider lacks %s; first turns keep the recall wait", missing)
        return False
    cls.prefetch = _wrap(cls.prefetch)
    logger.info("h5-voice: HA first turns skip the Hindsight recall wait (%s)", ", ".join(NO_WAIT_PREFIXES))
    return True


def _warm_openai() -> None:
    from agent.process_bootstrap import _load_openai_cls

    _load_openai_cls()


def _configured_memory_provider() -> str:
    from hermes_cli.config import load_config_readonly

    memory = load_config_readonly().get("memory")
    return str(memory.get("provider") or "") if isinstance(memory, dict) else ""


def _warm_memory_provider() -> None:
    """Run the configured provider's availability check, as the first build's ``resolve_memory_provider``
    would: it imports the provider's client. Skills stay unregistered; that remains the build's job."""
    from agent.memory_provider import is_core_memory_provider

    name = _configured_memory_provider()
    if not name or is_core_memory_provider(name):
        return
    from plugins.memory import load_memory_provider

    provider = load_memory_provider(name, register_skills=False)
    if provider is not None:
        provider.is_available()


def _warm_relay_hook() -> None:
    """Import what the relay's turn hook (``hooks.resolve_live_active_credential``) imports."""
    if _RELAY_MODULE in sys.modules:
        importlib.import_module(_RELAY_HOOK_IMPORT)


def _wrap_warmup(original):
    @functools.wraps(original)
    def warm():
        result = original()
        for step in (_warm_openai, _warm_memory_provider, _warm_relay_hook):
            try:
                step()
            except Exception as exc:  # the build imports lazily again, as before
                logger.warning("h5-voice: first-build warm-up skipped %s (%s)", step.__name__, exc)
        return result

    setattr(warm, _MARK, True)
    return warm


def patch_gateway_warmup() -> bool:
    """Wrap the gateway's boot warm-up, only in a process that has already loaded the gateway: dashboard,
    relay and CLI processes load plugins too and must not pay its import."""
    module = sys.modules.get(_GATEWAY_MODULE)
    original = getattr(module, _GATEWAY_WARMUP, None) if module is not None else None
    if original is None:
        return False
    if not getattr(original, _MARK, False):
        setattr(module, _GATEWAY_WARMUP, _wrap_warmup(original))
        logger.info("h5-voice: gateway boot warm-up also imports what the first turn loads lazily")
    return True


def register(ctx) -> None:
    patch_hindsight()
    patch_gateway_warmup()
