"""Tests for the graph-aware composite reranker and the FlashRank wrapper."""

from datetime import UTC, date, datetime
from pathlib import Path

from obsearch.core.graph import VaultGraph
from obsearch.core.vault import VaultService
from obsearch.retrieval.rerank import (
    DEFAULT_FLASHRANK_MODEL,
    Candidate,
    FlashRankReranker,
    GraphReranker,
    path_date,
    query_dates,
)


def write_note(vault_dir: Path, name: str, body: str) -> None:
    path = vault_dir / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body, encoding="utf-8")


def make_candidate(path: str, rank_score: float = 0.01, **kwargs) -> Candidate:
    return Candidate(
        chunk_id=f"chunk-{path}",
        source_path=path,
        title=kwargs.pop("title", Path(path).stem),
        content=kwargs.pop("content", f"body of {path}"),
        score=rank_score,
        retrieval_source=kwargs.pop("retrieval_source", "bm25"),
        **kwargs,
    )


def built_graph(tmp_path: Path) -> VaultGraph:
    write_note(tmp_path, "Roadmap.md", "# Roadmap\n\nSee [[Milestones]].\n")
    write_note(tmp_path, "Milestones.md", "# Milestones\n\n[[Roadmap]] feeds this.\n")
    write_note(tmp_path, "Recipes.md", "# Recipes\n\nUnconnected.\n")
    graph = VaultGraph()
    graph.build(VaultService(tmp_path).scan_documents())
    return graph


def test_noop_when_graph_not_ready():
    reranker = GraphReranker(VaultGraph())
    candidates = [make_candidate("A.md"), make_candidate("B.md")]

    assert reranker.rerank(candidates, "query") == candidates


def test_noop_with_fewer_than_two_candidates(tmp_path: Path):
    reranker = GraphReranker(built_graph(tmp_path))
    single = [make_candidate("Roadmap.md")]

    assert reranker.rerank(single, "query") == single


def test_graph_proximity_promotes_connected_notes(tmp_path: Path):
    reranker = GraphReranker(built_graph(tmp_path))
    # Recipes arrives first from RRF but is connected to nothing; the linked
    # pair supports each other through proximity and backlinks, enough for
    # Roadmap to overtake the rank-0 hit.
    candidates = [
        make_candidate("Recipes.md"),
        make_candidate("Roadmap.md"),
        make_candidate("Milestones.md"),
    ]

    reranked = reranker.rerank(candidates, "")
    assert reranked[0].source_path == "Roadmap.md"


def test_title_match_boosts_result(tmp_path: Path):
    # Five standalone notes: no graph edges, so the only differences are
    # rank position and title match. In a pool of this size the title
    # weight (0.20) outweighs one adjacent-rank step (0.10).
    graph = VaultGraph()
    names = ["Recipes.md", "Roadmap.md", "Garden.md", "Travel.md", "Music.md"]
    for name in names:
        write_note(tmp_path, name, f"# {Path(name).stem}\n")
    graph.build(VaultService(tmp_path).scan_documents())
    reranker = GraphReranker(graph)

    candidates = [make_candidate(name) for name in names]
    reranked = reranker.rerank(candidates, "roadmap")
    assert reranked[0].source_path == "Roadmap.md"


def test_dense_similarity_outweighs_rrf_rank_position(tmp_path: Path):
    graph = VaultGraph()
    write_note(tmp_path, "A.md", "# A\n")
    write_note(tmp_path, "B.md", "# B\n")
    write_note(tmp_path, "C.md", "# C\n")
    graph.build(VaultService(tmp_path).scan_documents())
    reranker = GraphReranker(graph)

    # RRF placed A first, but C's cosine similarity is far higher; the
    # pool-normalised dense signal must win over rank position.
    candidates = [
        make_candidate("A.md", retrieval_source="dense", dense_score=0.30),
        make_candidate("B.md", retrieval_source="dense", dense_score=0.28),
        make_candidate("C.md", retrieval_source="dense", dense_score=0.90),
    ]

    reranked = reranker.rerank(candidates, "")
    assert reranked[0].source_path == "C.md"


def test_recency_prefers_newer_note_all_else_equal(tmp_path: Path):
    graph = VaultGraph()
    write_note(tmp_path, "Old.md", "# Old\n")
    write_note(tmp_path, "New.md", "# New\n")
    graph.build(VaultService(tmp_path).scan_documents())
    reranker = GraphReranker(graph)

    def gap(with_dates: bool) -> float:
        kwargs_old = {"modified_at": datetime(2020, 1, 1, tzinfo=UTC)} if with_dates else {}
        kwargs_new = {"modified_at": datetime(2026, 1, 1, tzinfo=UTC)} if with_dates else {}
        reranked = reranker.rerank(
            [make_candidate("Old.md", **kwargs_old), make_candidate("New.md", **kwargs_new)],
            "",
        )
        scores = {c.source_path: c.score for c in reranked}
        return scores["Old.md"] - scores["New.md"]

    # Old.md keeps the better rank-position (semantic fallback) score, but
    # New.md's recency advantage must shrink the gap versus the neutral-0.5
    # fallback used when no dates are known.
    assert gap(with_dates=True) < gap(with_dates=False)


class FakeRanker:
    """Stands in for flashrank.Ranker: reverses the pool with fixed logits."""

    def rerank(self, request):
        passages = list(reversed(request.passages))
        return [
            {"id": p["id"], "score": float(10 - i)} for i, p in enumerate(passages)
        ]


def test_flashrank_disabled_without_cached_model(tmp_path: Path):
    reranker = FlashRankReranker(cache_dir=tmp_path / "flashrank", allow_download=False)

    assert not reranker.is_ready
    candidates = [make_candidate("A.md"), make_candidate("B.md")]
    # No model on disk and downloads forbidden — must be a true no-op.
    assert reranker.rerank("query", candidates) == candidates


def test_flashrank_ignores_an_empty_model_directory(tmp_path: Path):
    """An interrupted download leaves the directory there but empty.

    `.exists()` passed on it, which sent a `serve` process to the network from
    inside an MCP request — the thing plan §7.10 exists to prevent.
    """

    cache = tmp_path / "flashrank"
    (cache / DEFAULT_FLASHRANK_MODEL).mkdir(parents=True)
    reranker = FlashRankReranker(cache_dir=cache, allow_download=False)

    assert not reranker.is_ready


def test_flashrank_reorders_and_normalises_scores(tmp_path: Path):
    reranker = FlashRankReranker(cache_dir=tmp_path, ranker=FakeRanker())
    candidates = [
        make_candidate("A.md"),
        make_candidate("B.md"),
        make_candidate("C.md"),
    ]

    reranked = reranker.rerank("query", candidates)
    # FakeRanker reverses the input order.
    assert [c.source_path for c in reranked] == ["C.md", "B.md", "A.md"]
    # Cross-encoder logits are min-max normalised into 0–1 within the pool.
    assert reranked[0].score == 1.0
    assert reranked[-1].score == 0.0


def test_flashrank_empty_pool_is_noop(tmp_path: Path):
    reranker = FlashRankReranker(cache_dir=tmp_path, ranker=FakeRanker())
    assert reranker.rerank("query", []) == []


def test_path_date_reads_daily_note_filenames():
    assert path_date("Journal/2024-01-08.md") == date(2024, 1, 8)
    # A month-only stem is the first of that month.
    assert path_date("Journal/2024-01.md") == date(2024, 1, 1)
    # A date followed by a title is still a date.
    assert path_date("Journal/2024-01-08 Monday standup.md") == date(2024, 1, 8)


def test_path_date_ignores_undated_and_impossible_names():
    assert path_date("People/Marta.md") is None
    assert path_date("Reference/Systems/Rate-Limiting.md") is None
    assert path_date("") is None
    # Well-formed but not a real date.
    assert path_date("Journal/2024-13-40.md") is None
    # A number inside a title must not be read as the note's date.
    assert path_date("Reading/Four-Thousand-Weeks.md") is None


def test_query_dates_only_fires_on_explicit_references():
    assert query_dates("what did I decide in January") == ({1}, set())
    assert query_dates("how does this november compare to last november") == ({11}, set())
    assert query_dates("what happened in March 2024") == ({3}, {2024})
    # Nothing temporal in the query at all.
    assert query_dates("how do we shard the database") == (set(), set())


def test_dated_note_promoted_when_query_names_its_month(tmp_path: Path):
    """The January entry never says "January" — only its filename does.

    The pool carries dense scores, as a real one does. Without them
    ``_semantic_score`` falls back to ``1 - rank/n``, which in a pool of
    three is a 0.33 gap per two ranks — an artefact of the fixture size
    rather than anything the date signal should have to overcome.
    """

    graph = VaultGraph()
    names = ["Journal/2024-01-08.md", "Journal/2024-11-05.md", "Notes/Ideas.md"]
    for name in names:
        write_note(tmp_path, name, f"# {Path(name).stem}\n\nNo month named here.\n")
    graph.build(VaultService(tmp_path).scan_documents())
    reranker = GraphReranker(graph)

    # The November note leads on semantics — it is the note that happens to
    # contain the word "January" in the real vault — and the January entry
    # is close behind. The filename date is what has to break the tie.
    candidates = [
        make_candidate("Journal/2024-11-05.md", retrieval_source="dense", dense_score=0.60),
        make_candidate("Notes/Ideas.md", retrieval_source="dense", dense_score=0.40),
        make_candidate("Journal/2024-01-08.md", retrieval_source="dense", dense_score=0.52),
    ]
    reranked = reranker.rerank(candidates, "what did I decide in January")
    assert reranked[0].source_path == "Journal/2024-01-08.md"

    # …and with the signal switched off, the semantic leader wins instead:
    # the promotion is attributable to the date, not to anything else.
    without = GraphReranker(graph, date_weight=0.0).rerank(
        candidates, "what did I decide in January"
    )
    assert without[0].source_path == "Journal/2024-11-05.md"


def test_date_signal_silent_when_query_has_no_month(tmp_path: Path):
    """A query with no date reference must rank exactly as before."""

    graph = VaultGraph()
    names = ["Journal/2024-01-08.md", "Journal/2024-11-05.md", "Notes/Ideas.md"]
    for name in names:
        write_note(tmp_path, name, f"# {Path(name).stem}\n")
    graph.build(VaultService(tmp_path).scan_documents())
    candidates = [make_candidate(n) for n in names]

    with_dates = GraphReranker(graph).rerank(candidates, "how do we shard the database")
    without = GraphReranker(graph, date_weight=0.0).rerank(
        candidates, "how do we shard the database"
    )
    assert [c.source_path for c in with_dates] == [c.source_path for c in without]
    assert [c.score for c in with_dates] == [c.score for c in without]
