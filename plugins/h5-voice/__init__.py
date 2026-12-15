"""h5-voice (REQ-4): a Home Assistant session's first turn does not wait on Hindsight recall.

The vendored Hindsight plugin starts a session's first recall on its first turn and joins it for up
to ``_PREFETCH_JOIN_SECONDS`` (3 s). Recall on .101 takes 2.2-3.5 s (CPU rerank), so every HA voice
first turn paid ~3 s before the model call and rarely got memory for it (HERMES-76 §7). For sessions
the identity adapter names ``ha-*``, this starts that recall in the background and returns at once;
the result reaches turn 2, exactly as a recall that missed the join already did. Every other session,
and every later turn, keeps the stock behaviour.

Patched at runtime so neither core nor the vendored plugin (``scripts/h5_vendored_hindsight.py``
keeps it byte-equal to the catalog pin) is edited. If a re-vendor renames what this relies on, the
patch is skipped with a warning and ``tests/plugins/test_h5_voice.py`` fails.
"""

from __future__ import annotations

import functools
import importlib
import logging

logger = logging.getLogger(__name__)

# Session ids the hermes identity adapter gives Home Assistant conversations (Assist, Nest phrases).
NO_WAIT_PREFIXES = ("ha-",)
# Provider internals the wrapper uses; checked on an instance before patching.
REQUIRED_ATTRS = ("prefetch", "queue_prefetch", "_finish_prefetch", "_recall_disabled",
                  "_recall_sync", "_prefetch_queued", "_session_id")
_PROVIDER_MODULE = "plugins.memory.hindsight"
_MARK = "__h5_voice__"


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


def register(ctx) -> None:
    patch_hindsight()
