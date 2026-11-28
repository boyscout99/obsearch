"""Tests for the progress record a running reindex exposes.

The point of the record is that it can be read *while* the rebuild holds the
index lock — a poll that had to wait for the lock would only ever answer once
the thing it reports on had finished.
"""

import asyncio
import json
from pathlib import Path
from threading import Event, Thread

import pytest

from obsearch.core.vault import VaultService
from obsearch.retrieval.search import SearchService
from obsearch.server.mcp import create_mcp_server

from fake_embeddings import FakeBackend
from test_semantic_index import make_semantic_index, write_note


class BlockingBackend(FakeBackend):
    """Holds the embed loop open so a poll can be taken mid-run."""

    def __init__(self) -> None:
        super().__init__()
        self.entered = Event()
        self.release = Event()

    def embed_texts(self, texts):
        self.entered.set()
        self.release.wait(timeout=5)
        return super().embed_texts(texts)


def test_progress_is_idle_before_anything_has_run(tmp_path: Path):
    index, _vectors, _ = make_semantic_index(tmp_path)

    progress = index.progress_snapshot()

    assert progress["running"] is False
    assert progress["phase"] == "idle"
    assert progress["error"] is None
    assert progress["total"] == 0


def test_progress_tracks_a_run_and_settles_at_the_total(tmp_path: Path):
    vault = tmp_path / "vault"
    for i in range(3):
        write_note(vault, f"Note{i}.md", f"# Note {i}\n\nwaves and marine life {i}\n")

    index, _vectors, _ = make_semantic_index(tmp_path)
    index.reindex()

    progress = index.progress_snapshot()
    assert progress["running"] is False
    assert progress["phase"] == "idle"
    assert progress["done"] == 3
    assert progress["total"] == 3
    assert progress["embedded"] == 3
    # The final counts survive the run, so a poll that lands just after the
    # end shows a finished bar rather than an empty one.
    assert progress["started_at"] is not None
    assert progress["finished_at"] is not None


def test_progress_is_readable_while_the_rebuild_runs(tmp_path: Path):
    vault = tmp_path / "vault"
    for i in range(3):
        write_note(vault, f"Note{i}.md", f"# Note {i}\n\nwaves {i}\n")

    backend = BlockingBackend()
    index, _vectors, _ = make_semantic_index(tmp_path, backend=backend)

    thread = Thread(target=index.reindex, daemon=True)
    thread.start()
    assert backend.entered.wait(timeout=5), "the embed loop never started"

    progress = index.progress_snapshot()
    assert progress["running"] is True
    assert progress["phase"] == "embedding"
    assert progress["total"] == 3

    backend.release.set()
    thread.join(timeout=10)
    assert not thread.is_alive()
    assert index.progress_snapshot()["running"] is False


def test_reindex_does_not_block_other_tool_calls(tmp_path: Path):
    """The core fix, at the layer it actually broke.

    The SDK runs a *sync* tool inline on the event loop, so while
    ``reindex_vault`` was sync the server answered nothing at all for the whole
    rebuild — ``index_status``, ``search_vault`` and any progress poll
    included. A progress bar is impossible until this holds, which is why it
    is asserted here rather than left to a manual check.
    """

    vault_dir = tmp_path / "vault"
    for i in range(3):
        write_note(vault_dir, f"Note{i}.md", f"# Note {i}\n\nwaves {i}\n")

    backend = BlockingBackend()
    index, _vectors, _ = make_semantic_index(tmp_path, backend=backend)
    vault = VaultService(vault_dir)
    mcp = create_mcp_server(vault, index, SearchService(index, vault))

    async def exercise():
        rebuild = asyncio.create_task(mcp.call_tool("reindex_vault", {}))
        assert await asyncio.to_thread(backend.entered.wait, 5), "embed loop never started"

        # Must answer while the rebuild is still inside the embed loop. The
        # backend releases itself after 5s, so a regression fails the
        # assertions below rather than hanging the suite.
        polled = await asyncio.wait_for(mcp.call_tool("reindex_progress", {}), timeout=5)

        backend.release.set()
        await rebuild
        return polled

    result = asyncio.run(exercise())
    progress = json.loads(result.content[0].text)

    assert progress["running"] is True
    assert progress["phase"] == "embedding"


def test_progress_records_an_unavailable_backend(tmp_path: Path):
    vault = tmp_path / "vault"
    write_note(vault, "Ocean.md", "# Ocean\n\nwaves\n")

    index, _vectors, _ = make_semantic_index(tmp_path, backend=FakeBackend(available=False))
    index.reindex()

    progress = index.progress_snapshot()
    assert progress["running"] is False
    assert "unavailable" in progress["error"]


def test_progress_stops_running_when_the_rebuild_raises(tmp_path: Path):
    """A record stuck on running=True would leave a bar spinning forever."""

    vault = tmp_path / "vault"
    write_note(vault, "Ocean.md", "# Ocean\n\nwaves\n")

    index, _vectors, _ = make_semantic_index(tmp_path)

    def explode():
        raise RuntimeError("scan failed")

    index._vault.scan_documents = explode  # type: ignore[method-assign]

    with pytest.raises(RuntimeError):
        index.reindex()

    progress = index.progress_snapshot()
    assert progress["running"] is False
    assert progress["phase"] == "idle"
    assert "scan failed" in progress["error"]


def test_concurrent_first_searches_build_the_index_once(tmp_path: Path):
    # mcp 2.x runs sync tools on worker threads, so two first `search_vault`
    # calls can both reach `ensure_ready` before either has built anything.
    vault_dir = tmp_path / "vault"
    write_note(vault_dir, "Note.md", "# Note\n\nwaves\n")
    index, _vectors, _ = make_semantic_index(tmp_path, backend=FakeBackend())

    entered, release = Event(), Event()
    rebuilds = []
    original = index._rebuild

    def gated_rebuild(progress):
        # Held *before* `_built` flips, with the index lock taken.
        rebuilds.append(1)
        entered.set()
        release.wait(5)
        return original(progress)

    index._rebuild = gated_rebuild

    first = Thread(target=index.ensure_ready)
    first.start()
    assert entered.wait(5), "first build never started"
    second = Thread(target=index.ensure_ready)
    second.start()
    # Let the second caller get past the unlocked `_built` check and park on
    # the lock; it cannot get further while the first build holds it.
    second.join(0.2)
    assert second.is_alive()
    release.set()
    first.join(5)
    second.join(5)

    assert len(rebuilds) == 1
