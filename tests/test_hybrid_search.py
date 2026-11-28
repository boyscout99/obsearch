"""Tests for hybrid (dense + BM25) search with RRF merge."""

import logging
from pathlib import Path

from obsearch.core.vault import VaultService
from obsearch.index.bm25 import BM25Index
from obsearch.index.manifest import ManifestStore
from obsearch.index.service import IndexService
from obsearch.index.vectors import VectorIndex
from obsearch.privacy import PrivacyEngine, PrivacyRules
from obsearch.retrieval.search import (
    SearchService,
    _meaningful_bm25_query,
    resolve_dense_floor,
)

from fake_embeddings import FakeBackend


def write_note(vault_dir: Path, name: str, body: str) -> None:
    path = vault_dir / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body, encoding="utf-8")


def make_search(
    tmp_path: Path,
    policy=None,
    backend: FakeBackend | None = None,
    dense_relevance_floor: float | None = None,
):
    vault = VaultService(tmp_path / "vault", policy=policy)
    index = IndexService(
        vault,
        ManifestStore(tmp_path / "manifest.json"),
        vectors=VectorIndex(tmp_path / "chroma", collection_name="vault_public"),
        embedder=backend or FakeBackend(),
    )
    return (
        SearchService(index, vault, dense_relevance_floor=dense_relevance_floor),
        index,
    )


def seed_vault(vault: Path) -> None:
    write_note(vault, "Ocean.md", "# Ocean\n\nField notes on waves and marine life.\n")
    write_note(vault, "Coffee.md", "# Coffee\n\nDialing in espresso extraction.\n")
    write_note(vault, "Bread.md", "# Bread\n\nSourdough starter schedule.\n")
    write_note(vault, "Bikes.md", "# Bikes\n\nChain maintenance log.\n")


def test_conceptual_query_hits_via_dense_with_no_keyword_overlap(tmp_path: Path):
    seed_vault(tmp_path / "vault")
    search, _ = make_search(tmp_path)

    # "sea" appears in no note; only the fake synonym table connects it to
    # waves/marine — a pure semantic hit.
    results = search.search("sea", top_k=3)
    assert results
    assert results[0].source_path == "Ocean.md"
    assert results[0].retrieval_source == "dense"


def test_keyword_and_dense_agreement_is_tagged_and_ranked_first(tmp_path: Path):
    seed_vault(tmp_path / "vault")
    search, _ = make_search(tmp_path)

    results = search.search("espresso", top_k=3)
    assert results[0].source_path == "Coffee.md"
    assert results[0].retrieval_source == "dense+bm25"
    assert results[0].score == 1.0  # normalised top hit


def test_keyword_only_hit_still_works(tmp_path: Path):
    seed_vault(tmp_path / "vault")
    search, _ = make_search(tmp_path)

    # "sourdough" is in no fake synonym group → BM25 must carry it.
    results = search.search("sourdough", top_k=3)
    assert results
    assert results[0].source_path == "Bread.md"
    assert "bm25" in results[0].retrieval_source


def test_dense_unavailable_falls_back_to_bm25(tmp_path: Path):
    seed_vault(tmp_path / "vault")
    search, index = make_search(tmp_path, backend=FakeBackend(available=False))

    results = search.search("espresso", top_k=3)
    assert results
    assert results[0].source_path == "Coffee.md"
    assert results[0].retrieval_source == "bm25"


def test_relevance_floor_returns_nothing_when_nothing_is_close(tmp_path: Path):
    """A confident wrong answer is worse than admitting the vault has none."""

    vault = tmp_path / "vault"
    # Every note sits in a concept group, so an unrelated query is far from
    # all of them rather than accidentally adjacent to a concept-less note.
    write_note(vault, "Ocean.md", "# Ocean\n\nwaves and marine life\n")
    write_note(vault, "Coffee.md", "# Coffee\n\nespresso and caffeine\n")
    write_note(vault, "Budget.md", "# Budget\n\nsavings and finance\n")
    # The floor is an explicit input, not a constant: it is an absolute
    # cosine, so it only means anything alongside the model that produced
    # the vectors.
    search, _ = make_search(tmp_path, dense_relevance_floor=0.40)

    # The vault has never heard of this, and BM25 abstains too — there is no
    # evidence anywhere, so the honest answer is an empty list.
    assert search.search("kubernetes operator", top_k=5) == []

    # The floor is a floor, not a mute button: a query the vault *can*
    # answer still returns its answer.
    assert search.search("espresso", top_k=5)


def test_relevance_floor_never_fires_without_semantic_search(tmp_path: Path):
    """Guard: keyword-only mode must not be silenced by a dense threshold."""

    seed_vault(tmp_path / "vault")
    search, _ = make_search(
        tmp_path, backend=FakeBackend(available=False), dense_relevance_floor=0.40
    )

    # No dense arm ran, so there is no cosine to compare against the floor.
    results = search.search("sourdough", top_k=3)
    assert results and results[0].source_path == "Bread.md"


def test_no_floor_is_applied_when_none_is_calibrated(tmp_path: Path):
    """The default is no floor: a wrong one is worse than none.

    An absolute cosine threshold belongs to an embedding model. Inheriting
    one measured elsewhere either never fires or silences everything, and
    both failures are invisible from the outside — so an uncalibrated model
    keeps answering and says so in the log.
    """

    vault = tmp_path / "vault"
    write_note(vault, "Ocean.md", "# Ocean\n\nwaves and marine life\n")
    write_note(vault, "Coffee.md", "# Coffee\n\nespresso and caffeine\n")
    search, _ = make_search(tmp_path)

    assert search.search("kubernetes operator", top_k=5) != []


def test_floor_resolution_is_per_model():
    """Only a model somebody measured gets a floor."""

    # Measured on the validation vault.
    assert resolve_dense_floor("ollama:qwen3-embedding:4b") == 0.40
    # Also measured: no value separates answerable from unanswerable here,
    # so the honest table entry is "no floor", not a borrowed number.
    assert resolve_dense_floor("fastembed:sentence-transformers/all-MiniLM-L6-v2") is None
    # Never measured — must not inherit the qwen3 number.
    assert resolve_dense_floor("ollama:nomic-embed-text") is None


def test_floor_can_be_forced_or_disabled_from_config():
    assert resolve_dense_floor("ollama:nomic-embed-text", 0.5) == 0.5
    assert resolve_dense_floor("ollama:qwen3-embedding:4b", "off") is None
    assert resolve_dense_floor("ollama:qwen3-embedding:4b", "auto") == 0.40


def test_declining_to_apply_a_floor_is_logged(caplog):
    """Whichever way this goes, it must not be silent.

    "Never returns nothing" and "returns nothing constantly" look identical
    from outside the process, so the decision is stated at startup.
    """

    with caplog.at_level(logging.INFO, logger="obsearch.retrieval.search"):
        resolve_dense_floor("fastembed:sentence-transformers/all-MiniLM-L6-v2")
        resolve_dense_floor("ollama:nomic-embed-text")

    assert "No relevance floor is calibrated" in caplog.text
    assert "does not transfer" in caplog.text


def test_serve_time_privacy_check_hides_newly_private_note(tmp_path: Path):
    """Plan §7.9: a stale index can never leak a newly-private note."""

    vault = tmp_path / "vault"
    seed_vault(vault)
    policy = PrivacyEngine(PrivacyRules(), profile="public")
    search, index = make_search(tmp_path, policy=policy)

    results = search.search("sea", top_k=3)
    assert results and results[0].source_path == "Ocean.md"

    # The note becomes private on disk; NO reindex happens. Its vectors are
    # still in the store, but serve-time revalidation must drop it.
    write_note(
        vault, "Ocean.md",
        "---\nprivate: true\n---\n# Ocean\n\nField notes on waves and marine life.\n",
    )
    results = search.search("sea", top_k=3)
    assert all(r.source_path != "Ocean.md" for r in results)


def test_folder_filter_applies_to_dense_hits(tmp_path: Path):
    vault = tmp_path / "vault"
    write_note(vault, "work/Ocean.md", "# Ocean\n\nwaves and marine research\n")
    write_note(vault, "home/Beach.md", "# Beach\n\ntide pools and saltwater\n")
    search, _ = make_search(tmp_path)

    results = search.search("sea", top_k=5, folder="work")
    assert results
    assert all(r.source_path.startswith("work/") for r in results)


def test_bm25_query_stopword_filter():
    assert _meaningful_bm25_query("In which context was my iPhone mentioned?") == "iphone"
    # All-stopword queries fall back to the raw query. Harmless now: the raw
    # query still has to clear the document-frequency bar below.
    assert _meaningful_bm25_query("what is this") == "what is this"


def corpus_with_one_rare_term() -> BM25Index:
    """40 near-identical chunks plus one holding the only rare term."""

    index = BM25Index()
    texts = [f"entry {i} revisits the topic again after the interruption" for i in range(40)]
    texts.append("the pangolin arrived once")
    index.build([f"c{i}" for i in range(41)], texts)
    return index


def test_bm25_abstains_when_no_query_term_discriminates():
    """Ranking on stopword residue is worse than returning nothing."""

    index = corpus_with_one_rare_term()

    # "again"/"after" are in 40 of 41 chunks: a match on them is noise, and
    # BM25 would otherwise rank the whole corpus by where they fall.
    assert index.discriminating_tokens("again after") == []
    assert index.search("again after", n=5) == []


def test_bm25_still_ranks_a_decisive_rare_term():
    """The negative control: abstention must not mean suppressing BM25."""

    index = corpus_with_one_rare_term()

    assert index.discriminating_tokens("pangolin") == ["pangolin"]
    hits = index.search("pangolin", n=5)
    assert hits and hits[0][0] == "c40"
    # A rare term carries the query's whole IDF mass, so the lexical arm
    # keeps full weight in the fusion.
    assert index.confidence("pangolin", hits[0][1]) == 1.0


def test_bm25_confidence_is_zero_when_the_query_has_no_evidence():
    index = corpus_with_one_rare_term()

    assert index.confidence("again after", 12.0) == 0.0


def test_bm25_confidence_counts_terms_the_corpus_has_never_seen():
    """Half a query answered is not a confident answer.

    Measured on the validation vault: "kubernetes operator" read as 0.889
    confident, because "kubernetes" appears nowhere and so dropped out of
    the yardstick as well as out of the match — leaving one rare-ish term
    to certify a query about a subject the vault has never heard of.
    """

    index = corpus_with_one_rare_term()
    top = index.search("pangolin", n=1)[0][1]

    # Same match, but now only half the query had any support in the corpus.
    partial = index.confidence("pangolin kubernetes", top)
    assert partial < index.confidence("pangolin", top)
    assert 0.3 < partial < 0.75


def test_bm25_confidence_ignores_absent_stopwords():
    """Only content words count as forfeited evidence."""

    index = corpus_with_one_rare_term()
    top = index.search("pangolin", n=1)[0][1]

    # "of"/"an" are too short to be content terms; their absence is not
    # evidence that the vault cannot answer.
    assert index.confidence("pangolin of an", top) == index.confidence("pangolin", top)


def test_abstention_leaves_the_dense_arm_in_charge(tmp_path: Path):
    """End to end: a query with no rare term still returns dense hits."""

    vault = tmp_path / "vault"
    seed_vault(vault)
    search, _ = make_search(tmp_path)

    # "sea" reaches Ocean.md only through the fake synonym table; BM25 has
    # nothing to say about it and must not invent an ordering.
    results = search.search("sea", top_k=3)
    assert results
    assert results[0].source_path == "Ocean.md"
    assert results[0].retrieval_source == "dense"
