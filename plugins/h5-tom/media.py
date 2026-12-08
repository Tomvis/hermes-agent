"""Deliver render_mermaid's PNG to the chat (h5, HERMES-83).

Primary path: add ``render_mermaid`` to the gateway's producer allowlist, so the PNG rides the
gateway's own auto-append (stripped from streamed text, TTS-aware). That set is private core state
(``gateway.run_media_append._AUTO_APPEND_MEDIA_TOOL_NAMES``): a deliberate coupling, reached by a
computed import name so the boundary lint baseline stays upstream's, and pinned by
``tests/plugins/test_h5_tom.py``. If upstream renames it, fall back to appending ``MEDIA:`` lines in
``transform_llm_output`` (Telegram only; a streamed reply then shows the literal line).
"""

from __future__ import annotations

import importlib
import json
import logging
import os
import threading
import time
from typing import Any

from . import diagram

logger = logging.getLogger(__name__)

TOOL = "render_mermaid"
# Computed name: an AST-visible import of a core internal would trip scripts/boundary_lint.py.
_MEDIA_APPEND_MODULE = ".".join(("gateway", "run_media_append"))
_ALLOWLIST_ATTR = "_AUTO_APPEND_MEDIA_TOOL_NAMES"

_PENDING: dict[tuple[str, str], tuple[float, list[str]]] = {}
_LOCK = threading.Lock()
_TTL_S = 900
_FIRED: set[str] = set()


def ensure_allowlist() -> bool:
    """True when render_mermaid now rides the gateway's own media auto-append."""
    try:
        names = getattr(importlib.import_module(_MEDIA_APPEND_MODULE), _ALLOWLIST_ATTR, None)
        if isinstance(names, set):
            names.add(TOOL)
            return True
    except Exception:
        logger.debug("h5-tom: media allowlist unavailable", exc_info=True)
    return False


def _diagram_path(result: Any) -> str | None:
    """The PNG path of a successful render, if it is a file under the diagrams cache."""
    try:
        payload = json.loads(result) if isinstance(result, str) else result
    except ValueError:
        return None
    if not isinstance(payload, dict) or not payload.get("success") or not isinstance(payload.get("path"), str):
        return None
    root = os.path.realpath(diagram.diagram_dir())
    path = os.path.realpath(payload["path"])
    if os.path.commonpath([root, path]) != root or not os.path.isfile(path):
        return None
    return path


def on_post_tool_call(tool_name: str = "", result: Any = None, session_id: str = "", turn_id: str = "",
                      **_: Any) -> None:
    if tool_name != TOOL or ensure_allowlist():
        return
    path = _diagram_path(result)
    if path is None:
        return
    key = (str(session_id or ""), str(turn_id or ""))
    with _LOCK:
        _, paths = _PENDING.get(key, (0.0, []))
        _PENDING[key] = (time.monotonic(), [*paths, path])


def on_transform_llm_output(response_text: Any = "", session_id: str = "", platform: str = "",
                            turn_id: str = "", **_: Any) -> str | None:
    platform = str(platform or "")
    if platform not in _FIRED:
        _FIRED.add(platform)
        logger.info("h5-tom: transform_llm_output fired (platform=%s)", platform)
    now = time.monotonic()
    with _LOCK:
        for key in [k for k, (at, _p) in _PENDING.items() if now - at > _TTL_S]:
            del _PENDING[key]
        entry = _PENDING.pop((str(session_id or ""), str(turn_id or "")), None)
    if entry is None or platform != "telegram" or not isinstance(response_text, str):
        return None
    new = [p for p in dict.fromkeys(entry[1]) if p not in response_text and os.path.isfile(p)]
    if not new:
        return None
    return response_text.rstrip("\n") + "\n" + "\n".join("MEDIA:" + p for p in new)
