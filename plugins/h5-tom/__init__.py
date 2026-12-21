"""h5-tom (HERMES-83): Tom's chat extras as a bundled plugin.

* ``render_mermaid`` (toolset ``diagram``, Telegram by default): Mermaid -> PNG via Kroki. Skipped
  only if the fork's core ``tools/diagram_tool.py`` would register it, so the two never collide.
* Its PNG reaches the chat through the gateway's media auto-append (``media.py``).
* ``/recap [n]``: the last n user/assistant texts of this chat (after ``/resume``).
* ``whatsapp_send`` (toolset ``whatsapp``, HERMES-180): a WhatsApp message as the owner, for surfaces
  without ``terminal`` (HA voice). Listed only while the gateway runs WhatsApp.
"""

from __future__ import annotations

import importlib.util
import logging

import tools.registry as _core_tools

from . import diagram, media, recap, whatsapp

logger = logging.getLogger(__name__)

_CORE_MODULE = "tools.diagram_tool"


def core_diagram_registered() -> bool:
    """True when core registers its own render_mermaid. Since v0.23.6 core imports only the explicit
    ``tools.registry._TOOL_MODULES`` list, which h5 never extended: the fork file alone is dead code."""
    try:
        exists = importlib.util.find_spec(_CORE_MODULE) is not None
    except (ImportError, ValueError):
        exists = False
    return exists and _CORE_MODULE in getattr(_core_tools, "_TOOL_MODULES", ())


def register(ctx) -> None:
    if core_diagram_registered():
        logger.info("h5-tom: core render_mermaid present; plugin tool skipped")
    else:
        ctx.register_tool(
            "render_mermaid", "diagram", diagram.RENDER_MERMAID_SCHEMA,
            lambda args, **kw: diagram.render_mermaid(args.get("source"), args.get("title")),
            check_fn=diagram.check_requirements, emoji="📊", default_platforms=("telegram",),
        )
    ctx.register_tool(
        "whatsapp_send", "whatsapp", whatsapp.WHATSAPP_SEND_SCHEMA,
        lambda args, **kw: whatsapp.whatsapp_send(args.get("to"), args.get("message")),
        check_fn=whatsapp.check_requirements, emoji="💬", default_platforms=(),
    )
    ok = media.ensure_allowlist()
    logger.info("h5-tom: media via %s", "allowlist" if ok else "transform_llm_output")
    ctx.register_hook("post_tool_call", media.on_post_tool_call)  # never hold_stream
    ctx.register_hook("transform_llm_output", media.on_transform_llm_output)
    ctx.register_command("recap", recap.recap_command, description="Show the last messages of this chat")
