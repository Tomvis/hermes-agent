"""h5 (HERMES-83): omit blank optional arguments on MCP calls to servers that set
``mcp_servers.<name>.drop_empty_args``.

Models fill optional slots with "" / [] / {} / null; some servers reject them (Home Assistant
intents: "Received invalid slot info"). A ``tool_request`` middleware drops those keys before
hooks, approvals and dispatch see the call. Required arguments and non-blank values (0, False,
" ") are always kept.

Blankness is judged on schema-coerced values, as the core patch did: the agent loop runs this
middleware on raw model args and coerces only at dispatch, so "[]" or a nullable "null" must
count as blank and "" for an array (coerced to [""]) must not.
"""

from __future__ import annotations

import copy
import importlib
import logging
from typing import Any

from hermes_cli.config import load_config_readonly
from tools.registry import registry

logger = logging.getLogger(__name__)

_TRUE = frozenset({"true", "1", "yes", "on"})
_FALSE = frozenset({"false", "0", "no", "off"})
_WARNED: set[tuple[str, str]] = set()
# tool -> (server, optional names). Upstream main can park an MCP tool out of the registry and
# revive it on call; the memo keeps dropping for a tool whose schema was seen once.
_MEMO: dict[str, tuple[str, frozenset[str]]] = {}
# Core's dispatch-time coercion; not in the published plugin API, so imported by computed name.
_COERCION_MODULE = ".".join(("tools", "arg_coercion"))


def _load_coerce():
    try:
        return importlib.import_module(_COERCION_MODULE).coerce_tool_args
    except (ImportError, AttributeError):
        logger.warning("h5-mcp-args: %s.coerce_tool_args missing; judging raw args", _COERCION_MODULE)
        return lambda _name, args: args


_coerce = _load_coerce()


def _coerced(tool_name: str, args: dict) -> dict:
    """``args`` as dispatch will coerce them (on a copy: coercion mutates); raw args on failure."""
    try:
        out = _coerce(tool_name, copy.deepcopy(args))
    except Exception:
        logger.debug("h5-mcp-args: coercion failed for %s", tool_name, exc_info=True)
        return args
    return out if isinstance(out, dict) else args


def _boolish(value: Any, server: str) -> bool:
    """``drop_empty_args`` as a bool; absent or unparseable is off (warned once per value)."""
    if value is None:
        return False
    if isinstance(value, (bool, int, float)):
        return bool(value)
    if isinstance(value, str):
        word = value.strip().lower()
        if word in _TRUE:
            return True
        if word in _FALSE:
            return False
    key = (server, repr(value))
    if key not in _WARNED:
        _WARNED.add(key)
        logger.warning("h5-mcp-args: mcp_servers.%s.drop_empty_args=%r is not a boolean; treating as off",
                       server, value)
    return False


def optional_args(params: dict) -> frozenset[str] | None:
    """Property names a JSON schema does not require; None when it has no properties map."""
    props = params.get("properties") if isinstance(params, dict) else None
    if not isinstance(props, dict):
        return None
    required = params.get("required")
    return frozenset(props) - (set(required) if isinstance(required, list) else set())


def _blank(value: Any) -> bool:
    return value is None or (isinstance(value, (str, list, dict)) and len(value) == 0)


def drop_blank_optionals(tool_name: str = "", args: Any = None, **_: Any) -> dict | None:
    if not isinstance(args, dict) or not args or not str(tool_name).startswith("mcp__"):
        return None
    toolset = registry.get_toolset_for_tool(tool_name)
    server: str | None = None
    optional: frozenset[str] | None = None
    if toolset and toolset.startswith("mcp-"):
        server = toolset[4:]
        optional = optional_args((registry.get_schema(tool_name) or {}).get("parameters") or {})
        if optional is not None:
            _MEMO[tool_name] = (server, optional)
    else:
        server, optional = _MEMO.get(tool_name, (None, None))
    if server is None or optional is None:
        return None
    # Shared read-only cache: never mutate it.
    entry = (load_config_readonly().get("mcp_servers") or {}).get(server)
    if not isinstance(entry, dict) or not _boolish(entry.get("drop_empty_args"), server):
        return None
    fixed = _coerced(tool_name, args)
    drop = {k for k, v in fixed.items() if k in optional and _blank(v)}
    if not drop:
        return None
    # Keep raw values so dispatch coerces once; coerced keys only when coercion renamed some.
    base = args if fixed.keys() == args.keys() else fixed
    kept = {k: v for k, v in base.items() if k not in drop}
    logger.info("h5-mcp-args: dropped %s from %s", sorted(drop), tool_name)
    return {"args": kept, "source": "h5-mcp-args"}


def register(ctx) -> None:
    ctx.register_middleware("tool_request", drop_blank_optionals)
