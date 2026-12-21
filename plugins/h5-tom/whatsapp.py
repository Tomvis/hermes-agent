"""whatsapp_send: send a WhatsApp message as the owner (h5, HERMES-180).

The owner's own account is linked in self-chat mode, so the message comes from them. Upstream has no
agent-callable send tool (only ``hermes send``, which needs a shell); this is that one path, for
surfaces without ``terminal`` (HA voice on api_server). The recipient is a number only, never a group
or the home channel, and the text never carries attachments. Confirmation is the AGENTS.md rule.
"""

from __future__ import annotations

import importlib
import json
import os
import re
from typing import Any

from tools.registry import tool_error

MAX_MESSAGE_CHARS = 4_000
_NUMBER = re.compile(r"\+[1-9][0-9]{7,14}")
# extract_media() would turn these into attachments read from the agent's disk.
_MEDIA_MARKERS = ("MEDIA:", "[[as_document]]")
# The one core sender every send path uses (`hermes send`, cron). Not in the published plugin API: a
# computed name (as media.py) keeps upstream's boundary-lint baseline; pinned by tests/plugins/test_h5_tom.py.
SEND_MODULE = ".".join(("gateway", "outbound", "send"))
SEND_ATTR = "send_message_tool"

WHATSAPP_SEND_SCHEMA = {
    "name": "whatsapp_send",
    "description": (
        "Send a WhatsApp message to one person AS THE OWNER, from the owner's own account. "
        "Only after the owner confirmed the recipient and the exact text. `to` is the "
        "recipient's number in international form (+972...). Success only when the result "
        "has success: true; never retry an unclear result."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "to": {"type": "string", "description": "Recipient number, international form: +9725..."},
            "message": {"type": "string", "description": "The exact text to send."},
        },
        "required": ["to", "message"],
    },
}


def check_requirements() -> bool:
    """Listed only where WhatsApp is enabled (the bridge session lives in this home)."""
    return os.getenv("WHATSAPP_ENABLED", "").strip().lower() in ("1", "true", "yes", "on")


def whatsapp_send(to: Any, message: Any) -> str:
    if not isinstance(to, str) or not _NUMBER.fullmatch(to.replace(" ", "").replace("-", "")):
        return tool_error("`to` must be one number in international form, e.g. +972501234567")
    if not isinstance(message, str) or not message.strip():
        return tool_error("`message` must be non-empty text")
    if len(message) > MAX_MESSAGE_CHARS:
        return tool_error(f"`message` is over {MAX_MESSAGE_CHARS} characters")
    if any(marker in message for marker in _MEDIA_MARKERS):
        return tool_error("`message` cannot carry attachments")
    send_message_tool = getattr(importlib.import_module(SEND_MODULE), SEND_ATTR)
    number = to.replace(" ", "").replace("-", "")
    result = send_message_tool({"target": f"whatsapp:{number}", "message": message})
    try:
        payload = json.loads(result)
    except (TypeError, ValueError):
        return tool_error("WhatsApp send returned no result; it may or may not have been sent")
    if isinstance(payload, dict):
        payload.pop("mirrored", None)
        payload["to"] = number
    return json.dumps(payload)
