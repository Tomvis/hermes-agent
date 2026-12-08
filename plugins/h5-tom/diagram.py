"""render_mermaid: Mermaid source -> PNG through the operator's Kroki server (h5, HERMES-54/83).

For chats that cannot render Mermaid themselves (Telegram and other messaging apps); Desktop renders
```mermaid blocks natively and never lists the ``diagram`` toolset. The server comes from config
(``diagram.render_url``, e.g. ``http://kroki:8000``), never from the model, which supplies only the
source and a title. The PNG is written under ``$HERMES_HOME/cache/generated/diagrams/`` and the result
carries a ``MEDIA:`` tag for the gateway's auto-attach (see ``media.py``).
"""

from __future__ import annotations

import datetime
import os
import re
import uuid
from pathlib import Path
from typing import Any, Optional
from urllib.parse import urlsplit

from hermes_cli.config import cfg_get, load_config_readonly
from hermes_constants import get_hermes_home
from tools.registry import tool_error, tool_result

MAX_SOURCE_CHARS = 20_000
MAX_PNG_BYTES = 8 * 1024 * 1024
TIMEOUT_S = 30.0
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
_MAX_ERROR_CHARS = 600
_USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/143.0.0.0 Safari/537.36"
)
_FENCE = re.compile(r"^\s*```(?:mermaid)?[ \t]*\n(?P<body>.*?)\n?```\s*$", re.DOTALL | re.IGNORECASE)


def diagram_dir() -> Path:
    return get_hermes_home() / "cache" / "generated" / "diagrams"


def _render_base_url() -> Optional[str]:
    """``diagram.render_url`` when it is an absolute http(s) URL with a host, else None."""
    url = cfg_get(load_config_readonly(), "diagram", "render_url")
    if not isinstance(url, str) or not url.strip():
        return None
    parts = urlsplit(url.strip())
    if parts.scheme not in ("http", "https") or not parts.hostname:
        return None
    return url.strip().rstrip("/")


def check_requirements() -> bool:
    return _render_base_url() is not None


def _slug(title: Any) -> str:
    text = str(title or "").lower()
    slug = re.sub(r"[^a-z0-9]+", "-", text).strip("-")[:40].strip("-")
    return slug or "diagram"


def _clean_source(source: Any) -> Optional[str]:
    if not isinstance(source, str):
        return None
    match = _FENCE.match(source)
    text = (match.group("body") if match else source).strip("\n")
    return text if text.strip() else None


def save_png(body: bytes, title: Any) -> Path:
    """Write ``body`` atomically as ``<slug>_<YYYYmmdd_HHMMSS>_<uuid8>.png`` in the diagrams cache."""
    folder = diagram_dir()
    folder.mkdir(parents=True, exist_ok=True)
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    path = folder / f"{_slug(title)}_{stamp}_{uuid.uuid4().hex[:8]}.png"
    tmp = path.with_name(f".{path.name}.tmp")
    try:
        tmp.write_bytes(body)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
    return path


def render_mermaid(source: Any, title: Any = None) -> str:
    base = _render_base_url()
    if base is None:
        return tool_error("Diagram rendering is not configured (diagram.render_url).")
    text = _clean_source(source)
    if text is None:
        return tool_error("source must be non-empty Mermaid text.")
    if len(text) > MAX_SOURCE_CHARS:
        return tool_error(
            f"Mermaid source is {len(text)} characters; the limit is {MAX_SOURCE_CHARS}. Simplify the diagram.")

    import httpx

    try:
        with httpx.Client(timeout=TIMEOUT_S, follow_redirects=False, trust_env=False) as client:
            with client.stream(
                "POST", f"{base}/mermaid/png", content=text.encode("utf-8"),
                # text/plain first: Kroki then sends a syntax error as text, not as an error image.
                headers={"Content-Type": "text/plain; charset=utf-8", "Accept": "text/plain, image/png",
                         "User-Agent": _USER_AGENT},
            ) as response:
                body = bytearray()
                for chunk in response.iter_bytes():
                    body.extend(chunk)
                    if len(body) > MAX_PNG_BYTES:
                        return tool_error(f"Rendered image exceeds {MAX_PNG_BYTES} bytes. Simplify the diagram.")
                status = response.status_code
    except httpx.TimeoutException:
        return tool_error(f"The diagram renderer did not answer within {TIMEOUT_S:g} s.")
    except httpx.HTTPError as exc:
        return tool_error(f"The diagram renderer is unreachable: {type(exc).__name__}")

    if status != 200:
        raw = bytes(body)
        detail = "" if raw.startswith(PNG_MAGIC) else raw.decode("utf-8", "replace").strip()[:_MAX_ERROR_CHARS]
        return tool_error(f"Rendering failed (HTTP {status}): {detail or 'no detail'}. "
                          "Fix the Mermaid syntax and try again.")
    if not bytes(body).startswith(PNG_MAGIC):
        return tool_error("The diagram renderer returned something other than a PNG.")

    path = save_png(bytes(body), title)
    return tool_result(
        success=True, path=str(path), bytes=len(body), media=f"MEDIA:{path}",
        note="The PNG is attached to your reply automatically. Reply with a short caption; "
             "do not repeat the Mermaid source.")


RENDER_MERMAID_SCHEMA = {
    "name": "render_mermaid",
    "description": (
        "Render a Mermaid diagram to a PNG image attached to your reply. Any Mermaid type works "
        "(flowchart, sequence, class, state, ER, gantt, pie, mindmap, timeline). Use it whenever a diagram would "
        "help and this chat cannot display Mermaid code blocks itself (Telegram and other messaging "
        "apps): pass the Mermaid source here instead of writing a ```mermaid block. Wrap node and edge "
        "text in double quotes when it has ( ) [ ] { } : ; # or other punctuation: A[\"Hermes (tom)\"], "
        "not A[Hermes (tom)]. On an error (usually Mermaid syntax), fix the source and call it again."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "source": {"type": "string", "description": "Mermaid source, without a code fence."},
            "title": {"type": "string", "description": "Short title, used for the file name."},
        },
        "required": ["source"],
    },
}
