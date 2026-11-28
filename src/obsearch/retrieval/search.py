"""Search orchestration.

Hybrid retrieval — BM25 keyword hits and dense (semantic) hits are merged
with Reciprocal Rank Fusion — followed by the slice-5 quality stages:

1. **Graph expansion**: chunks from notes graph-connected to any retrieved
   note (shared tags or wikilinks in either direction) join the pool with a
   penalised score, letting the rerankers decide whether they are genuinely
   relevant.
2. **Graph-aware reranking**: composite of semantic signal, title match,
   graph proximity, backlink importance and recency.
3. **FlashRank**: cross-encoder final pass (no-op until its model has been
   downloaded by the ``index`` CLI).

When semantic search is unavailable (no vectors yet, model not downloaded,
Ollama down) the service degrades to keyword-only silently.

Every hit — including graph-expanded ones — is re-validated at serve time
through ``VaultService.load_document`` (decision §7.9): a note that became
private or was deleted after the last index run is dropped from results on
the very next request — a stale index can never leak it.
"""

import logging
import re

from obsearch.core.models import SearchResult
from obsearch.core.vault import VaultService
from obsearch.index.service import IndexService
from obsearch.retrieval.rerank import (
    Candidate,
    FlashRankReranker,
    GraphReranker,
)

logger = logging.getLogger(__name__)

# Fetch more chunk hits than requested so folder filtering and serve-time
# privacy revalidation can drop candidates without starving the result list.
_OVERSAMPLE_FACTOR = 5

# Standard RRF constant: dampens the gap between top ranks so one retriever
# cannot dominate the merge.
_RRF_K = 60

# Graph-expanded candidates enter the pool below every core hit: their score
# is the weakest core score times this factor. The rerankers promote them
# only when the topology/semantic signals genuinely support it.
_GRAPH_EXPANSION_FACTOR = 0.6

# Bound on graph-expanded neighbour notes per query, keeping the rerank pool
# small even around hub notes with dozens of connections.
_MAX_GRAPH_NEIGHBOURS = 8

# Cosine similarity the best dense hit must reach for the vault to be
# considered capable of answering at all. Below it, obsearch returns nothing
# rather than a confidently-ranked wrong answer.
#
# The comparison happens *before* the `score / top_score` normalisation on
# purpose: that normalisation makes rank 1 read 1.00 whether or not anything
# matched, so the published score describes position, not confidence, and
# cannot be used as a floor.
#
# The number is absolute, so it belongs to a model rather than to obsearch —
# two encoders put the same query/passage pair at different cosines. A floor
# calibrated for one and applied to another has two silent failure modes: it
# never fires, or it fires on everything. So a model gets a floor only once
# somebody has measured one for it, and an unmeasured model gets no floor at
# all rather than an inherited guess.
#
# Measured on the 42-case validation vault (see the plugin repo's
# test/retrieval-report.md):
#
#   qwen3-embedding:4b, with the query instruction prefix — the two
#   unanswerable queries score 0.30 and 0.38, the weakest answerable one
#   0.41. 0.40 separates them, though only just.
#
#   all-MiniLM-L6-v2 (the fastembed default) — no separating value exists:
#   the unanswerable "kubernetes operator" scores 0.35, above three queries
#   the vault genuinely answers (0.25, 0.33, 0.35). Any floor that silences
#   the first also silences the others, so this model gets None. Rescaling
#   by the corpus's own similarity distribution was measured and does not
#   help: the overlap is a property of the encoder, not of the scale.
_CALIBRATED_DENSE_FLOORS: dict[str, float | None] = {
    "qwen3-embedding": 0.40,
    "all-minilm-l6-v2": None,
}

# Config value meaning "use the calibration table"; the alternative is an
# explicit float, or None/"off" to disable the floor outright.
FLOOR_AUTO = "auto"


def resolve_dense_floor(model_id: str, configured: float | str | None = FLOOR_AUTO) -> float | None:
    """Return the relevance floor to apply, or ``None`` for no floor.

    Args:
        model_id: Embedding backend identity (``ollama:qwen3-embedding:4b``).
        configured: ``[retrieval] dense_relevance_floor`` from the config: a
            float to force one, ``"off"`` to disable, ``"auto"`` (default) to
            look the model up in the calibration table.
    """

    if configured is None or (isinstance(configured, str) and configured.lower() == "off"):
        return None
    if isinstance(configured, int | float):
        return float(configured)

    lowered = model_id.lower()
    for marker, floor in _CALIBRATED_DENSE_FLOORS.items():
        if marker in lowered:
            if floor is None:
                logger.info(
                    "[SEARCH] No relevance floor is calibrated for %s — obsearch will "
                    "always return its best guess rather than returning nothing. Set "
                    "[retrieval] dense_relevance_floor in config.toml to override.",
                    model_id,
                )
            return floor
    logger.info(
        "[SEARCH] Embedding model %s has no calibrated relevance floor, so none is "
        "applied: an absolute cosine threshold measured on another model does not "
        "transfer. Set [retrieval] dense_relevance_floor to supply one.",
        model_id,
    )
    return None

# Stop-words stripped from queries before BM25 search. BM25 relies on IDF,
# but in a personal vault common words ("notes", "mentioned", "context")
# appear almost everywhere, so their IDF is too low to be useful and they
# swamp results with noise. The dense retriever sees the full query.
_BM25_STOP_WORDS: frozenset[str] = frozenset({
    "a", "an", "the", "in", "on", "at", "to", "of", "is", "it",
    "i", "my", "me", "we", "be", "do", "so", "as", "if", "or",
    "and", "for", "not", "but", "with", "that", "this", "from",
    "was", "are", "did", "has", "had", "have", "were",
    "which", "who", "what", "where", "when", "how", "why",
    "there", "here",
    # High-frequency Obsidian vault words that contribute noise to BM25.
    "note", "notes", "context", "use", "using",
    "can", "will", "get", "got", "also", "about", "into", "more",
    # Meta-question verbs: they describe the query action, not the subject.
    "mentioned", "mention", "mentions", "described", "describe",
    "discussed", "discuss", "talked", "talk", "said", "say",
    "written", "write", "wrote", "recorded", "record",
    "referenced", "reference", "found", "find", "related", "relate",
    "associated", "linked", "link", "involving", "involve",
    "containing", "contain", "regarding", "concerning", "concern",
    "suggest", "suggests", "suggested", "show", "shows", "shown",
    "appear", "appears", "appeared",
})


def _meaningful_bm25_query(query_text: str) -> str:
    """Strip stopwords from a query for BM25; fall back to the original.

    Args:
        query_text: Raw user query string.

    Returns:
        Filtered query containing only meaningful tokens, or the original
        query when filtering would leave nothing to search for.
    """

    tokens = [
        t for t in re.findall(r"\w+", query_text.lower())
        if len(t) > 2 and t not in _BM25_STOP_WORDS
    ]
    return " ".join(tokens) if tokens else query_text


def _rrf(rank: int) -> float:
    return 1.0 / (_RRF_K + rank + 1)


class SearchService:
    """Run hybrid retrieval and return ranked, privacy-validated results."""

    def __init__(
        self,
        index: IndexService,
        vault: VaultService,
        reranker: FlashRankReranker | None = None,
        dense_relevance_floor: float | None = None,
    ) -> None:
        """Initialize the service.

        Args:
            index: Index service exposing BM25 and dense retrieval (both
                built lazily / read from disk on first search).
            vault: Privacy-enforcing vault access used to re-validate every
                hit against the note's *current* on-disk state.
            reranker: Optional FlashRank cross-encoder for the final pass;
                ``None`` (tests, minimal wiring) skips that stage.
            dense_relevance_floor: Minimum cosine the best dense hit must
                reach before any result is returned. ``None`` — the default —
                applies no floor, because the threshold is model-specific and
                only the caller knows which model is loaded; see
                :func:`resolve_dense_floor`.
        """

        self._index = index
        self._vault = vault
        self._graph_reranker = GraphReranker(index.graph)
        self._reranker = reranker
        self._dense_relevance_floor = dense_relevance_floor

    def search(
        self,
        query: str,
        *,
        top_k: int = 5,
        folder: str | None = None,
    ) -> list[SearchResult]:
        """Return the top-k ranked results for a query.

        Args:
            query: Natural-language or keyword query text.
            top_k: Maximum number of results to return.
            folder: Optional vault subfolder to restrict results to.
        """

        prefix = folder.strip("/") + "/" if folder else None
        n = max(top_k * _OVERSAMPLE_FACTOR, 25)

        # BM25 first: search_chunks() triggers the lazy first-run index build,
        # so the dense store and vault graph are synced before they are used.
        bm25_query = _meaningful_bm25_query(query)
        bm25_hits = self._index.search_chunks(bm25_query, n=n)
        dense_hits = self._index.search_dense(query, n=n)

        # Rank position alone cannot tell a decisive rare-term match from a
        # list scraped together off middling terms — RRF hands both the same
        # rank-1 weight. Scale the lexical arm by how much of the query's
        # available IDF its top hit actually captured, so a confident keyword
        # answer keeps full weight and a weak one yields to the dense arm.
        bm25_weight = (
            self._index.bm25_confidence(bm25_query, bm25_hits[0][1]) if bm25_hits else 0.0
        )

        # --- RRF merge ---
        # candidates: chunk_id -> (source_path, title, content)
        candidates: dict[str, tuple[str, str, str]] = {}
        scores: dict[str, float] = {}
        for rank, (chunk, _score) in enumerate(bm25_hits):
            candidates[chunk.chunk_id] = (chunk.source_path, chunk.title, chunk.content)
            scores[chunk.chunk_id] = (
                scores.get(chunk.chunk_id, 0.0) + _rrf(rank) * bm25_weight
            )
        bm25_ids = set(candidates)
        dense_cosine: dict[str, float] = {}
        for rank, hit in enumerate(dense_hits):
            scores[hit.chunk_id] = scores.get(hit.chunk_id, 0.0) + _rrf(rank)
            dense_cosine[hit.chunk_id] = max(0.0, 1.0 - hit.distance)
            # Prefer the in-memory chunk content (fresher than the persisted
            # vector store when a note changed since the last reindex).
            if hit.chunk_id not in candidates:
                chunk = self._index.get_chunk(hit.chunk_id)
                if chunk is not None:
                    candidates[hit.chunk_id] = (chunk.source_path, chunk.title, chunk.content)
                else:
                    candidates[hit.chunk_id] = (hit.source_path, hit.title, hit.content)

        # --- Relevance floor ---
        # Only ever applied when one is calibrated for the loaded model, and
        # only when the dense arm actually ran: an empty `dense_cosine` means
        # semantic search is unavailable (no vectors, model not downloaded,
        # Ollama down), and keyword-only retrieval must keep degrading
        # gracefully rather than start returning nothing.
        floor = self._dense_relevance_floor
        if floor is not None and dense_cosine and max(dense_cosine.values()) < floor:
            return []

        ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)

        # --- Folder filter, dedupe, serve-time privacy validation ---
        validated: dict[str, bool] = {}

        def _allowed(source_path: str) -> bool:
            """Serve-time privacy/existence check, once per note per query."""
            if source_path not in validated:
                validated[source_path] = (
                    self._vault.load_document(source_path) is not None
                )
            return validated[source_path]

        pool: list[Candidate] = []
        seen_chunks: set[tuple[str, str]] = set()
        for chunk_id, score in ranked:
            source_path, title, content = candidates[chunk_id]
            if prefix and not source_path.startswith(prefix):
                continue
            # The same note content can appear under two chunk ids when the
            # persisted vector store lags behind the in-memory BM25 build;
            # collapse such duplicates onto the higher-ranked hit.
            content_key = (source_path, content)
            if content_key in seen_chunks:
                continue
            if not _allowed(source_path):
                continue
            if chunk_id in bm25_ids and chunk_id in dense_cosine:
                retrieval_source = "dense+bm25"
            elif chunk_id in dense_cosine:
                retrieval_source = "dense"
            else:
                retrieval_source = "bm25"
            seen_chunks.add(content_key)
            pool.append(
                Candidate(
                    chunk_id=chunk_id,
                    source_path=source_path,
                    title=title,
                    content=content,
                    score=score,
                    retrieval_source=retrieval_source,
                    modified_at=self._index.modified_at(source_path),
                    dense_score=dense_cosine.get(chunk_id),
                )
            )
            if len(pool) >= n:
                break

        pool.extend(self._expand_via_graph(pool, prefix, _allowed))

        # --- Reranking: graph-aware composite, then cross-encoder ---
        pool = self._graph_reranker.rerank(pool, query)
        if self._reranker is not None:
            pool = self._reranker.rerank(query, pool)

        top = pool[:top_k]
        top_score = top[0].score if top and top[0].score > 0 else 1.0
        return [
            SearchResult(
                source_path=c.source_path,
                title=c.title,
                # Normalised to the top hit so the 0–1 scale stays readable
                # regardless of which pipeline stage scored last.
                score=c.score / top_score,
                content=c.content,
                retrieval_source=c.retrieval_source,
                graph_connector=c.graph_connector,
            )
            for c in top
        ]

    def _expand_via_graph(
        self,
        pool: list[Candidate],
        prefix: str | None,
        allowed,
    ) -> list[Candidate]:
        """Return penalised candidates from notes connected to the pool.

        Neighbours are discovered through the vault graph (shared tags or
        wikilinks in either direction), constrained to the folder perimeter
        — without that check graph expansion would silently reintroduce
        out-of-scope notes — and privacy-validated like every other hit.

        Args:
            pool: Core candidates from the RRF merge, best-first.
            prefix: Normalised folder prefix filter, if any.
            allowed: Per-query memoised serve-time privacy check.
        """

        graph = self._index.graph
        if not pool or not graph.is_ready:
            return []

        pool_paths = {c.source_path for c in pool}
        # Map each neighbour to the first retrieved note that connects to it,
        # so results can explain why a note appears ("via Projects/Budget.md").
        neighbour_to_connector: dict[str, str] = {}
        for candidate in pool:
            for nb_path in graph.connected_paths(candidate.source_path):
                if nb_path in pool_paths or nb_path in neighbour_to_connector:
                    continue
                if prefix and not nb_path.startswith(prefix):
                    continue
                if not allowed(nb_path):
                    continue
                neighbour_to_connector[nb_path] = candidate.source_path
                if len(neighbour_to_connector) >= _MAX_GRAPH_NEIGHBOURS:
                    break
            if len(neighbour_to_connector) >= _MAX_GRAPH_NEIGHBOURS:
                break

        base_score = min(c.score for c in pool) * _GRAPH_EXPANSION_FACTOR
        expanded: list[Candidate] = []
        for nb_path, connector in neighbour_to_connector.items():
            chunks = self._index.chunks_for_path(nb_path)
            if not chunks:
                continue
            first = chunks[0]
            expanded.append(
                Candidate(
                    chunk_id=first.chunk_id,
                    source_path=nb_path,
                    title=first.title,
                    content=first.content,
                    score=base_score,
                    retrieval_source="graph",
                    modified_at=self._index.modified_at(nb_path),
                    graph_connector=connector,
                )
            )
        return expanded
