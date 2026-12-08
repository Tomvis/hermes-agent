"""/recap: the last user/assistant texts of this chat (h5, HERMES-29/83).

A chat platform cannot replay a resumed transcript, so ``/resume`` then ``/recap`` shows what it
resumed. Tool traffic and empty assistant turns are skipped.
"""

from __future__ import annotations

import contextlib
import logging
from collections.abc import Mapping
from typing import Any

import persistence_assembly
from hermes_constants import get_hermes_home
from persistence.conversation.messages import ConversationRequest

logger = logging.getLogger(__name__)

DEFAULT_TURNS = 6
MAX_TURNS = 20


def coerce_text(content: Any) -> str:
    """``content`` as text: a string, or the text parts of a block list joined by newlines."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return str(content)
    parts: list[str] = []
    for block in content:
        text = block if isinstance(block, str) else block.get("text") if isinstance(block, Mapping) else None
        if isinstance(text, str) and (text or isinstance(block, str)):
            parts.append(text)
    return "\n".join(parts)


def tail(history: list, turns: int = DEFAULT_TURNS, budget: int = 2500) -> str:
    lines: list[str] = []
    for message in reversed(history or []):
        role = message.get("role")
        if role not in ("user", "assistant"):
            continue
        text = " ".join(coerce_text(message.get("content")).split())
        if not text:
            continue
        limit = 200 if role == "user" else 400
        text = text if len(text) <= limit else text[: limit - 1].rstrip() + "…"
        line = ("👤 " if role == "user" else "🤖 ") + text
        if lines and sum(len(x) for x in lines) + len(line) > budget:
            break
        lines.append(line)
        if len(lines) == turns:
            break
    return "\n\n".join(reversed(lines))


def _turns(raw_args: str) -> int:
    try:
        return max(1, min(MAX_TURNS, int((raw_args or "").strip())))
    except ValueError:
        return DEFAULT_TURNS


def recap_command(raw_args: str = "", session_id: str = "", **_: Any) -> str:
    turns = _turns(raw_args)
    if not session_id:
        return "No active session."
    try:
        with persistence_assembly.open_persistence_reader(get_hermes_home(), patience_s=2) as reader:
            sid = session_id
            with contextlib.suppress(Exception):  # follow compression to the live tip
                sid = reader.lineage.tip(session_id) or session_id
            messages = [m.as_openai_message()
                        for m in reader.messages.read_conversation(sid, ConversationRequest())]
    except Exception:
        logger.warning("h5-tom: /recap could not read session %s", session_id, exc_info=True)
        return "Could not read this chat's history."
    return tail(messages, turns=turns) or "Nothing to recap yet."
