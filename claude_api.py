"""Optional translation through the Claude API. Off unless the owner turns it on.

Everything else in AllKlaro stays on this Mac. This module is the one place
that sends conversation text to another company, so it does nothing until two
things are true: the optional package is installed (`uv sync --extra claude`)
and the owner has said yes, with `ALLKLARO_CLAUDE=1` or by creating the file
`~/.config/allklaro/claude`. Audio never leaves the Mac either way.

Credentials come from the SDK's own lookup: `ant auth login`, or
ANTHROPIC_API_KEY.
"""
import logging
import os
from pathlib import Path

try:
    import anthropic
except ImportError:  # the optional extra is not installed
    anthropic = None

log = logging.getLogger("translator.claude")

# Measured 2026-12-22 on 253 finished cards from a real hour, blind judge:
# major errors on 1% of cards, against 5% for gemma4:26b doing the same job.
MODEL = "claude-sonnet-5-6"
FLAG_PATH = Path.home() / ".config" / "allklaro" / "claude"
TIMEOUT_SEC = 8.0               # the slowest of a 4-minute live test was 2.9 s
_client = None


def enabled() -> bool:
    """The owner said yes. The variable wins over the file, both ways."""
    env = os.environ.get("ALLKLARO_CLAUDE")
    if env is not None:
        return env.lower() not in ("", "0", "off", "false", "no")
    return FLAG_PATH.exists()


def ready() -> bool:
    return enabled() and anthropic is not None


def client():
    """One client for the process, so connections are reused."""
    global _client
    if _client is None:
        _client = anthropic.AsyncAnthropic(timeout=TIMEOUT_SEC, max_retries=1)
    return _client


async def translate(messages: list[dict]) -> str | None:
    """Answer the same messages Ollama would get; None on any failure."""
    if not ready():
        return None
    try:
        reply = await client().beta.messages.create(
            model=MODEL, max_tokens=4096,
            system="\n\n".join(m["content"] for m in messages
                               if m["role"] == "system"),
            messages=[m for m in messages if m["role"] != "system"],
            output_config={"effort": "low"},
            # A declined sentence is retried on another Claude model.
            betas=["server-side-fallback-2026-07-01"], fallbacks="default")
    except Exception as exc:
        log.warning("Claude translation failed: %s", exc)
        return None
    if reply.stop_reason != "end_turn":
        log.warning("Claude translation stopped early: %s", reply.stop_reason)
        return None
    return "".join(b.text for b in reply.content
                   if b.type == "text").strip() or None
