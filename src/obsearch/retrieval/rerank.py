"""Second-stage ranking: graph-aware composite scoring + FlashRank.

After hybrid retrieval (dense + BM25 + RRF) the candidate pool is re-scored
twice:

1. :class:`GraphReranker` — a weighted combination of the semantic signal,
   query-vs-title token overlap, graph proximity (fraction of other retrieved
   notes directly connected), vault-wide backlink importance, and recency.
2. :class:`FlashRankReranker` — a cross-encoder (flashrank, ONNX) acting as
   the final semantic arbiter.

Both stages are true no-ops when their prerequisites are missing (graph not
built, model not downloaded), so search degrades gracefully rather than
failing. Model download policy follows plan §7.10: the FlashRank model is
fetched during the ``index`` CLI run only — the MCP server process never
downloads inside a request.
"""

import logging
import math
import re
import threading
from dataclasses import dataclass, replace
from datetime import date, datetime
from pathlib import Path, PurePosixPath

from obsearch.core.graph import VaultGraph

logger = logging.getLogger(__name__)

DEFAULT_FLASHRANK_MODEL = "ms-marco-TinyBERT-L-2-v2"

# Minimum number of results required to compute meaningful graph features.
# With fewer results the proximity feature has no peers to compare against.
_MIN_RESULTS_FOR_GRAPH = 2

# English stopwords that add noise to title-match scoring.
_STOPWORDS = frozenset({
    "the", "and", "for", "are", "was", "that", "this", "with", "from",
    "have", "has", "had", "but", "not", "you", "all", "can", "her",
    "his", "its", "our", "out", "who", "did", "she", "how", "into",
    "than", "more", "also", "been", "what", "when", "your", "use",
})


@dataclass(frozen=True)
class Candidate:
    """One retrieval candidate flowing through the reranking pipeline.

    Attributes:
        chunk_id: Stable chunk identifier.
        source_path: Vault-relative note path.
        title: Note title (may be empty; rerankers fall back to the stem).
        content: Chunk text.
        score: Current pipeline score — each stage replaces it.
        retrieval_source: ``dense`` | ``bm25`` | ``dense+bm25`` | ``graph``.
        modified_at: Note modification time for the recency signal.
        dense_score: Cosine-derived similarity when the chunk was a dense
            hit; ``None`` for BM25-only and graph-expanded candidates.
        graph_connector: For graph-expanded candidates, the retrieved note
            this one is connected to.
    """

    chunk_id: str
    source_path: str
    title: str
    content: str
    score: float
    retrieval_source: str
    modified_at: datetime | None = None
    dense_score: float | None = None
    graph_connector: str | None = None


def _tokenize(text: str) -> list[str]:
    """Return meaningful lowercase tokens from *text* for title matching.

    Filters out tokens shorter than 3 characters and common stopwords so
    that incidental word matches (articles, prepositions) don't inflate
    the title score.
    """

    raw = re.findall(r"[a-z0-9]+", text.lower())
    seen: set[str] = set()
    tokens: list[str] = []
    for tok in raw:
        if len(tok) >= 3 and tok not in _STOPWORDS and tok not in seen:
            seen.add(tok)
            tokens.append(tok)
    return tokens


_MONTHS = {
    "january": 1, "february": 2, "march": 3, "april": 4, "may": 5, "june": 6,
    "july": 7, "august": 8, "september": 9, "october": 10, "november": 11,
    "december": 12,
    "jan": 1, "feb": 2, "mar": 3, "apr": 4, "jun": 6, "jul": 7, "aug": 8,
    "sep": 9, "sept": 9, "oct": 10, "nov": 11, "dec": 12,
}

# Daily-note filenames: `2024-01-08`, `2024-01`, and either followed by a
# title (`2024-01-08 Monday standup`). Anchored at the start of the stem so
# an incidental number inside a title is never read as the note's date.
_PATH_DATE_RE = re.compile(r"^(\d{4})-(\d{2})(?:-(\d{2}))?(?:\b|_|$)")

# Four-digit years, bounded so an ordinary quantity ("3000 requests") and a
# time ("1430") cannot masquerade as one.
_YEAR_RE = re.compile(r"\b(19|20)\d{2}\b")


def path_date(source_path: str) -> date | None:
    """Return the date encoded in a note's filename, if it has one.

    Daily notes are the commonest organising convention in personal vaults,
    and without this the pipeline treats ``2024-01-08.md`` as an opaque
    string — a query about January cannot reach it because the note never
    says "January" anywhere in its text.

    Args:
        source_path: Vault-relative note path.

    Returns:
        The parsed date (day defaulting to the 1st for ``YYYY-MM`` stems),
        or ``None`` when the filename encodes no date.
    """

    if not source_path:
        return None
    match = _PATH_DATE_RE.match(PurePosixPath(source_path).stem)
    if match is None:
        return None
    year, month, day = match.group(1), match.group(2), match.group(3)
    try:
        return date(int(year), int(month), int(day) if day else 1)
    except ValueError:
        # A well-formed but impossible date (2024-13-40) is not a date.
        return None


def query_dates(query: str) -> tuple[set[int], set[int]]:
    """Return the (months, years) a query explicitly refers to.

    Only explicit references count. A signal that fired on every query
    would quietly become a second recency term and reorder results that
    have nothing to do with dates.

    Args:
        query: User query text.

    Returns:
        Month numbers and four-digit years named in the query.
    """

    lowered = query.lower()
    months = {
        number for word, number in _MONTHS.items()
        if re.search(rf"\b{word}\b", lowered)
    }
    years = {int(m.group(0)) for m in _YEAR_RE.finditer(lowered)}
    return months, years


class GraphReranker:
    """Graph-aware composite reranker.

    Runs *before* FlashRank so the cross-encoder acts as the final semantic
    arbiter. Returns the input unchanged when the vault graph has not been
    built or there are fewer than two candidates (no peers to compare).
    """

    def __init__(
        self,
        vault_graph: VaultGraph,
        semantic_weight: float = 0.50,
        title_weight: float = 0.20,
        proximity_weight: float = 0.15,
        backlink_weight: float = 0.10,
        recency_weight: float = 0.05,
        date_weight: float = 0.25,
    ) -> None:
        """Initialise the reranker.

        Args:
            vault_graph: In-memory vault graph providing topology signals.
            semantic_weight: Weight of the dense-similarity/rank signal (0–1).
            title_weight: Weight of the query-vs-title token overlap (0–1).
            proximity_weight: Weight of the graph proximity signal (0–1).
            backlink_weight: Weight of the backlink importance signal (0–1).
            recency_weight: Weight of the note recency signal (0–1).
            date_weight: Weight of the filename-date match (0–1). Additive
                on top of the others and only ever non-zero when the query
                names a month or year, so it cannot disturb a query that is
                not about time.
        """

        self._graph = vault_graph
        self._semantic_weight = semantic_weight
        self._title_weight = title_weight
        self._proximity_weight = proximity_weight
        self._backlink_weight = backlink_weight
        self._recency_weight = recency_weight
        self._date_weight = date_weight

    def rerank(self, candidates: list[Candidate], query: str = "") -> list[Candidate]:
        """Re-score and reorder *candidates*, best-first.

        Args:
            candidates: Ordered candidate pool (best-first from RRF).
            query: Original user query, used for title-match boosting.
        """

        if not self._graph.is_ready:
            logger.debug("[GRAPH-RERANK] Graph not ready — returning original order")
            return candidates
        if len(candidates) < _MIN_RESULTS_FOR_GRAPH:
            return candidates

        n = len(candidates)
        unique_paths = list(dict.fromkeys(c.source_path for c in candidates))

        # ── Backlink scores (note level) ──────────────────────────────────
        # log1p prevents hub/MOC notes with hundreds of backlinks from
        # drowning out every other signal.
        log_max = math.log1p(self._graph.get_max_backlink_count())
        backlink_by_path = {
            p: (math.log1p(self._graph.get_backlink_count(p)) / log_max if log_max > 0 else 0.0)
            for p in unique_paths
        }

        # ── Graph proximity (note level) ──────────────────────────────────
        # Fraction of other unique retrieved notes directly connected to this
        # one; computed per note (not per chunk) so multi-chunk notes don't
        # inflate their own score.
        n_peers = max(1, len(unique_paths) - 1)
        proximity_by_path = {
            p: sum(
                1 for other in unique_paths
                if other != p and self._graph.are_connected(p, other)
            ) / n_peers
            for p in unique_paths
        }

        # ── Recency (note level, from modified_at) ────────────────────────
        valid_dates = [c.modified_at for c in candidates if c.modified_at is not None]
        if len(valid_dates) >= 2:
            oldest = min(valid_dates)
            date_range = (max(valid_dates) - oldest).total_seconds()
        else:
            oldest = None
            date_range = 0.0

        def _recency_score(dt: datetime | None) -> float:
            """Normalise *dt* to 0–1 (newest=1); neutral 0.5 when unknown."""
            if dt is None or date_range == 0.0 or oldest is None:
                return 0.5
            return (dt - oldest).total_seconds() / date_range

        # ── Semantic signal ───────────────────────────────────────────────
        # Dense hits carry a cosine-derived similarity; min-max normalise it
        # within the current pool so the full 0–1 range is used regardless of
        # the vault's absolute similarity distribution. BM25-only and
        # graph-expanded candidates have no cosine — rank position is their
        # fallback.
        dense_scores = [c.dense_score for c in candidates if c.dense_score is not None]
        if len(dense_scores) >= 2:
            min_dense = min(dense_scores)
            dense_range = max(dense_scores) - min_dense
        else:
            min_dense = dense_range = 0.0

        def _semantic_score(candidate: Candidate, rank: int) -> float:
            if candidate.dense_score is not None and dense_range > 0.001:
                return (candidate.dense_score - min_dense) / dense_range
            return 1.0 - (rank / n)

        # ── Title match ───────────────────────────────────────────────────
        # Word-boundary token overlap (never substring) so "plan" doesn't
        # match "planning"; the filename stem stands in for a missing title
        # so a well-named note like Projects/Roadmap.md still benefits.
        query_tokens = _tokenize(query)

        def _title_score(candidate: Candidate) -> float:
            if not query_tokens:
                return 0.0
            title = candidate.title
            if not title and candidate.source_path:
                stem = PurePosixPath(candidate.source_path).stem
                title = stem.replace("-", " ").replace("_", " ")
            title_tokens = set(_tokenize(title))
            if not title_tokens:
                return 0.0
            return sum(1 for t in query_tokens if t in title_tokens) / len(query_tokens)

        # ── Filename date match ───────────────────────────────────────────
        # A daily note answers "what did I decide in January" through its
        # filename and nothing else: the text inside it never names the
        # month. Silent unless the query actually asks about a date.
        query_months, query_years = query_dates(query)

        def _date_score(candidate: Candidate) -> float:
            if not query_months and not query_years:
                return 0.0
            note_date = path_date(candidate.source_path)
            if note_date is None:
                return 0.0
            # A named year alone (2024) matches the whole year; a named
            # month alone matches that month in any year; both together
            # must agree, so "January 2024" cannot pull in a 2023 entry.
            month_ok = not query_months or note_date.month in query_months
            year_ok = not query_years or note_date.year in query_years
            return 1.0 if month_ok and year_ok else 0.0

        # ── Composite scoring ─────────────────────────────────────────────
        scored: list[tuple[Candidate, float]] = []
        for rank, candidate in enumerate(candidates):
            composite = (
                self._semantic_weight * _semantic_score(candidate, rank)
                + self._title_weight * _title_score(candidate)
                + self._proximity_weight * proximity_by_path[candidate.source_path]
                + self._backlink_weight * backlink_by_path[candidate.source_path]
                + self._recency_weight * _recency_score(candidate.modified_at)
                + self._date_weight * _date_score(candidate)
            )
            scored.append((replace(candidate, score=round(composite, 6)), composite))

        scored.sort(key=lambda x: x[1], reverse=True)
        reranked = [c for c, _ in scored]
        logger.debug(
            "[GRAPH-RERANK] Reranked %d candidate(s) — top: %s (%.4f)",
            n, reranked[0].source_path, scored[0][1],
        )
        return reranked


class FlashRankReranker:
    """Cross-encoder reranker backed by flashrank (ONNX, CPU-only).

    The model is loaded lazily on the first rerank call so the MCP server
    starts instantly. When the model is not in the cache and downloads are
    not allowed (every process except the ``index`` CLI, plan §7.10), or
    flashrank fails for any reason, reranking silently degrades to a no-op.
    """

    def __init__(
        self,
        cache_dir: Path,
        model_name: str = DEFAULT_FLASHRANK_MODEL,
        allow_download: bool = False,
        ranker=None,
    ) -> None:
        """Initialise the reranker without loading the model.

        Args:
            cache_dir: Directory flashrank stores its model in (persistent,
                shared across uvx environments).
            model_name: flashrank model identifier.
            allow_download: Permit a first-run model download on load. Only
                the ``index`` CLI sets this.
            ranker: Pre-built ranker (tests inject a fake here).
        """

        self._cache_dir = cache_dir
        self._model_name = model_name
        self._allow_download = allow_download
        self._ranker = ranker
        self._failed = False
        # mcp 2.x runs sync tools on worker threads, so two first searches can
        # arrive together; without this both would load the model.
        self._load_lock = threading.Lock()

    def _model_cached(self) -> bool:
        """Return whether the model directory holds anything worth loading.

        An `.exists()` check passed on an *empty* directory — one left behind
        by an interrupted download, or created by anything that can write to
        the cache — which then sent a `serve` process to the network from
        inside a request, contrary to plan §7.10. Requiring actual content
        makes the common accident (a half-finished download) fail the check
        too, which is the more valuable half of the fix.
        """

        model_dir = self._cache_dir / self._model_name
        try:
            return any(model_dir.iterdir())
        except OSError:
            return False

    @property
    def is_ready(self) -> bool:
        """Return whether a rerank call would actually rerank."""

        if self._ranker is not None:
            return True
        return not self._failed and (self._allow_download or self._model_cached())

    def ensure_model(self) -> bool:
        """Load the model now (downloading if permitted); True on success.

        Called by the ``index`` CLI so the one-time download happens with
        progress output there, never inside an MCP request.
        """

        return self._load() is not None

    def _load(self):
        if self._ranker is not None or self._failed:
            return self._ranker
        with self._load_lock:
            return self._load_locked()

    def _load_locked(self):
        if self._ranker is None and not self._failed:
            if not self._allow_download and not self._model_cached():
                return None
            try:
                from flashrank import Ranker

                self._cache_dir.mkdir(parents=True, exist_ok=True)
                self._ranker = Ranker(
                    model_name=self._model_name, cache_dir=str(self._cache_dir)
                )
                logger.info("[RERANK] Loaded flashrank model: %s", self._model_name)
            except Exception as exc:
                self._failed = True
                logger.warning("[RERANK] flashrank unavailable (%s) — reranking disabled", exc)
        return self._ranker

    def rerank(self, query: str, candidates: list[Candidate]) -> list[Candidate]:
        """Reorder *candidates* by cross-encoder relevance, best-first.

        Scores are written back into ``Candidate.score`` (min-max normalised
        to 0–1 within the pool) so any downstream sort preserves the
        cross-encoder ordering. Returns the input unchanged on any failure.

        Note that this *replaces* the graph composite rather than combining
        with it, so any signal the cross-encoder cannot read — a filename
        date, graph proximity — is discarded here. Blending the two was
        measured and reverted: it cost `privacy-therapy-full` and
        `multihop-pager-permanent`, both of which survived in the top five
        on scores of 0.00–0.11, by compressing the score distribution and
        displacing marginal survivors.

        Args:
            query: User query string.
            candidates: Candidate pool, typically GraphReranker output.
        """

        ranker = self._load()
        if ranker is None or not candidates:
            return candidates
        try:
            from flashrank import RerankRequest

            # Prepend the note title so the cross-encoder can match queries
            # against notes whose body never repeats the title term (e.g. a
            # "Roadmap" note that only lists expenses).
            passages = [
                {
                    "id": c.chunk_id,
                    "text": f"{c.title}\n{c.content}" if c.title else c.content,
                }
                for c in candidates
            ]
            items = ranker.rerank(RerankRequest(query=query, passages=passages))

            # Raw scores are cross-encoder logits; min-max normalise within
            # the pool so they are comparable to every other pipeline score.
            raw_by_id: dict[str, float] = {
                item["id"]: float(item.get("score", 0.0))
                for item in items
                if item.get("id") is not None
            }
            if len(raw_by_id) >= 2:
                s_min, s_max = min(raw_by_id.values()), max(raw_by_id.values())
                s_range = s_max - s_min
                norm_by_id = {
                    cid: (s - s_min) / s_range if s_range > 1e-9 else 0.5
                    for cid, s in raw_by_id.items()
                }
            else:
                norm_by_id = {cid: 1.0 for cid in raw_by_id}

            by_id = {c.chunk_id: c for c in candidates}
            reordered = [
                replace(by_id[item["id"]], score=round(norm_by_id[item["id"]], 6))
                for item in items
                if item.get("id") in by_id
            ]
            # Append any candidates flashrank omitted (shouldn't happen, but safe).
            kept = {c.chunk_id for c in reordered}
            reordered.extend(c for c in candidates if c.chunk_id not in kept)
            return reordered
        except Exception as exc:
            logger.warning("[RERANK] Reranking failed (%s) — returning original order", exc)
            return candidates
