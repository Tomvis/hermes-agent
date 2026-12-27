"""h5-compaction (HERMES-181): an automatic compaction keeps every topic of the chat.

Core derives a FOCUS TOPIC from the last three user messages and tells the summarizer to give it 60-70% of
the summary and to shorten or omit everything else. That suits one long coding task. A Hermes chat is many
short unrelated requests, so it asks for the older ones to be lost; and without it the summarizer still
dropped every older topic in 2 of 12 runs, because nothing asks it to cover them all.

This removes the derived focus and ends the instructions with COVERAGE_RULE. ``/compress <focus>`` is
unchanged: there the user asked for that weighting.

Patched at runtime so core stays upstream's. If upstream renames what this relies on, the patch is skipped
with a warning and ``tests/plugins/test_h5_compaction.py`` fails.
"""

from __future__ import annotations

import functools
import logging

logger = logging.getLogger(__name__)

COVERAGE_RULE = """

TOPIC COVERAGE: The conversation may hold several unrelated topics, one after another. EVERY topic must appear in the summary, including the oldest and those already finished. Before writing, go through the turns (and the previous summary, if there is one) from the first to the last and note each separate request. The Detailed Session Log starts with the FIRST turn and has at least one bullet per topic: what was asked, the outcome, and its exact names, numbers and ids. If space is short, shorten every topic; never leave one out. The latest topic may get more detail, but not by dropping an older one."""

_MARK = "__h5_compaction__"
_REQUIRED_ATTRS = ("_derive_auto_focus_topic", "_build_summary_prompt")


def _no_auto_focus(cls, messages):
    return None


def _wrap_prompt(original):
    @functools.wraps(original)
    def build(self, content_to_summarize, summary_budget, focus_topic, *args, **kwargs):
        messages = original(self, content_to_summarize, summary_budget, focus_topic, *args, **kwargs)
        if not focus_topic:
            messages[0]["content"] += COVERAGE_RULE  # last, where core puts what takes precedence
        return messages

    setattr(build, _MARK, True)
    return build


def patch_compressor() -> bool:
    """Patch ``ContextCompressor`` once; False (and unpatched) when it can't be done safely."""
    try:
        from agent.context_compressor import ContextCompressor
    except ImportError as exc:
        logger.warning("h5-compaction: no context compressor (%s); compaction keeps core's focus", exc)
        return False
    missing = [name for name in _REQUIRED_ATTRS if not hasattr(ContextCompressor, name)]
    if missing:
        logger.warning("h5-compaction: compressor lacks %s; compaction keeps core's focus", missing)
        return False
    if getattr(ContextCompressor._build_summary_prompt, _MARK, False):
        return True
    ContextCompressor._derive_auto_focus_topic = classmethod(_no_auto_focus)
    ContextCompressor._build_summary_prompt = _wrap_prompt(ContextCompressor._build_summary_prompt)
    logger.info("h5-compaction: automatic compaction covers every topic")
    return True


def register(ctx) -> None:
    patch_compressor()
