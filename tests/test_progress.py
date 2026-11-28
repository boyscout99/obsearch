"""Tests for the CLI progress bar."""

import io

from obsearch.cli.progress import _format_duration, progress_bar


class _Tty(io.StringIO):
    """StringIO that claims to be a terminal."""

    def isatty(self) -> bool:
        return True


def _frames(stream: io.StringIO) -> list[str]:
    return [f for f in stream.getvalue().split("\r") if f]


def test_no_output_when_not_a_tty():
    # Piped output and the MCP stdio server must never see control codes.
    stream = io.StringIO()
    report = progress_bar("Embedding", stream)
    for i in range(4):
        report(i, 3)
    assert stream.getvalue() == ""


def test_draws_a_frame_per_tick():
    stream = _Tty()
    report = progress_bar("Embedding", stream)
    for i in range(4):
        report(i, 3)

    frames = _frames(stream)
    assert len(frames) == 4
    assert all(f.startswith("Embedding ") for f in frames)
    assert "0/3" in frames[0]
    assert "3/3" in frames[-1]


def test_completion_emits_newline_once():
    stream = _Tty()
    report = progress_bar("Embedding", stream)
    report(2, 2)
    report(3, 2)  # stray ticks past the total must not redraw
    assert stream.getvalue().count("\n") == 1
    assert len(_frames(stream)) == 1


def test_bar_fills_in_proportion():
    stream = _Tty()
    report = progress_bar("x", stream)
    report(0, 4)
    report(2, 4)
    report(4, 4)

    empty, half, full = _frames(stream)
    assert "█" not in empty
    assert "░" not in full
    assert half.count("█") == half.count("░")


def test_eta_appears_only_mid_run():
    stream = _Tty()
    report = progress_bar("x", stream)
    report(0, 2)
    report(1, 2)
    report(2, 2)

    start, middle, end = _frames(stream)
    assert "left" not in start  # no rate known yet
    assert "left" in middle
    assert "left" not in end


def test_zero_total_is_ignored():
    stream = _Tty()
    progress_bar("x", stream)(0, 0)
    assert stream.getvalue() == ""


def test_format_duration_units():
    assert _format_duration(0) == "0s"
    assert _format_duration(9.7) == "9s"
    assert _format_duration(64) == "1m04s"
    assert _format_duration(7890) == "2h11m"
