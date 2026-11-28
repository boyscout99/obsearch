"""Terminal progress bar for long-running CLI work.

Embedding a vault through Ollama runs at roughly one HTTP round-trip per
note, which on a 4B model is minutes of apparent silence. ``IndexService``
stays UI-free and just calls a ``(done, total)`` callback; this module turns
that into a bar.

Output goes to **stderr**, never stdout: `serve` hands stdout to the MCP
stdio transport, and `index` prints its result summary there, so a bar on
stdout would corrupt one and smear the other. Off a TTY (piped, CI, or the
MCP server) the callback degrades to a no-op and the existing log lines
carry the information instead.
"""

import sys
import time
from collections.abc import Callable
from typing import TextIO

_BAR_WIDTH = 28


def _format_duration(seconds: float) -> str:
    """Render a short human duration (``9s``, ``1m04s``, ``2h11m``)."""

    seconds = int(seconds)
    if seconds < 60:
        return f"{seconds}s"
    if seconds < 3600:
        return f"{seconds // 60}m{seconds % 60:02d}s"
    return f"{seconds // 3600}h{(seconds % 3600) // 60:02d}m"


def progress_bar(
    label: str, stream: TextIO | None = None
) -> Callable[[int, int], None]:
    """Return a ``(done, total)`` callback that draws an in-place bar.

    The returned callable is safe to hand to any caller: when the stream is
    not a terminal it does nothing at all, so callers never need to branch
    on interactivity themselves.

    Args:
        label: Short prefix shown before the bar (e.g. ``"Embedding"``).
        stream: Destination, defaulting to ``sys.stderr``.

    Returns:
        A callback taking the number of completed items and the total. It
        emits a trailing newline once ``done >= total``.
    """

    out = stream if stream is not None else sys.stderr
    if not (hasattr(out, "isatty") and out.isatty()):
        return lambda done, total: None

    started = time.monotonic()
    finished = False

    def report(done: int, total: int) -> None:
        nonlocal finished
        if finished or total <= 0:
            return
        elapsed = time.monotonic() - started
        fraction = min(1.0, done / total)
        filled = int(_BAR_WIDTH * fraction)
        bar = "█" * filled + "░" * (_BAR_WIDTH - filled)

        tail = _format_duration(elapsed)
        # An ETA before the first item completes would just be a division by
        # zero dressed up as information.
        if 0 < done < total:
            tail += f", ~{_format_duration(elapsed / done * (total - done))} left"

        out.write(f"\r{label} {bar} {done}/{total} ({tail})")
        if done >= total:
            out.write("\n")
            finished = True
        out.flush()

    return report
