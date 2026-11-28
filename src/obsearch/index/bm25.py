"""In-memory BM25 index for keyword-based retrieval."""

import logging
import re
from collections import Counter

logger = logging.getLogger(__name__)

# A query term occurring in more than this fraction of chunks carries no
# discriminating power. BM25 will still rank on it, but the ordering is then
# decided by where filler words happen to cluster rather than by evidence.
# Expressed as a document-frequency ratio rather than a raw IDF cut so the
# bar means the same thing in a 40-note vault and a 40,000-note one.
_MAX_DOC_FREQUENCY_RATIO = 0.05

# Floor under that ratio: in a vault small enough that 5% is less than two
# chunks BM25 is degenerate anyway, and cutting that hard would abstain on
# terms that are genuinely the best evidence available.
_MIN_DOC_FREQUENCY_ALLOWANCE = 2

# Below this many chunks, document frequency says nothing about whether a
# term is filler — 5% of twenty chunks is a single document — so the rule
# stands down rather than discarding the only evidence a small vault has.
# A term appearing in a minority of a handful of notes is still the best
# signal available, and the rerankers carry more of the load at that size.
_MIN_CORPUS_FOR_ABSTENTION = 25


def _tokenize(text: str) -> list[str]:
    return re.findall(r"\b\w+\b", text.lower())


class BM25Index:
    """Thin wrapper around rank_bm25.BM25Okapi for chunk retrieval."""

    def __init__(self) -> None:
        self._ids: list[str] = []
        self._index = None  # BM25Okapi, built lazily
        self._doc_freq: Counter[str] = Counter()

    def build(self, chunk_ids: list[str], texts: list[str]) -> None:
        """Build the index from a list of (chunk_id, text) pairs."""

        from rank_bm25 import BM25Okapi

        self._ids = list(chunk_ids)
        tokenized = [_tokenize(t) for t in texts]
        # Own the document frequencies: the abstention rule below decides
        # whether a query is searchable at all, so it must not rest on
        # rank_bm25 internals.
        self._doc_freq = Counter()
        for tokens in tokenized:
            self._doc_freq.update(set(tokens))
        self._index = BM25Okapi(tokenized)
        logger.info("[BM25] Index built with %d chunks", len(self._ids))

    def discriminating_tokens(self, query: str) -> list[str]:
        """Return the query tokens rare enough for BM25 to rank on.

        Drops tokens absent from the corpus (they can contribute nothing)
        and tokens so common that matching them is noise. An empty result
        means the query has no lexical evidence in this vault at all.

        Args:
            query: Keyword query text.
        """

        if not self.is_ready:
            return []
        corpus_size = len(self._ids)
        if corpus_size < _MIN_CORPUS_FOR_ABSTENTION:
            limit = corpus_size
        else:
            limit = max(
                _MIN_DOC_FREQUENCY_ALLOWANCE,
                int(corpus_size * _MAX_DOC_FREQUENCY_RATIO),
            )
        return [t for t in _tokenize(query) if 0 < self._doc_freq[t] <= limit]

    def idf_mass(self, tokens: list[str]) -> float:
        """Return the total IDF available to a query from *tokens*.

        Serves as the yardstick for how much of the obtainable lexical
        evidence a given hit actually captured.
        """

        if self._index is None:
            return 0.0
        return sum(max(0.0, self._index.idf.get(t, 0.0)) for t in tokens)

    def max_idf(self) -> float:
        """Return the IDF of the rarest term the corpus actually holds.

        Stands in for "the most any single term could have been worth here",
        which is what an absent term forfeits.
        """

        if self._index is None or not self._index.idf:
            return 0.0
        return max(0.0, max(self._index.idf.values()))

    def unsupported_tokens(self, query: str) -> list[str]:
        """Return the query's content tokens the corpus has never seen.

        Distinct from a token that is merely too common: a token with zero
        document frequency is a part of the question the vault holds no
        evidence about at all.

        Args:
            query: Keyword query text.
        """

        if not self.is_ready:
            return []
        return [t for t in _tokenize(query) if len(t) > 2 and self._doc_freq[t] == 0]

    def confidence(self, query: str, top_score: float) -> float:
        """Return 0–1 confidence that a BM25 ranking rests on evidence.

        A decisive rare-term match captures most of the query's IDF mass and
        scores 1.0, keeping full weight in the fusion. A list scraped
        together from partial matches on middling terms scores well below
        it, so the dense arm decides instead.

        The yardstick counts terms the corpus does *not* contain, each worth
        what the rarest real term is worth. Without that, a query is judged
        only against the part of itself the vault happens to know: one
        rare-ish match on "operator" made "kubernetes operator" — a subject
        this vault has never heard of — read as 0.889 confident, because the
        half of the query with no support at all was absent from the
        denominator as well as from the numerator.

        Args:
            query: Keyword query text.
            top_score: BM25 score of the query's best-ranked chunk.
        """

        mass = self.idf_mass(self.discriminating_tokens(query))
        if mass <= 0.0 or top_score <= 0.0:
            return 0.0
        forfeited = len(self.unsupported_tokens(query)) * self.max_idf()
        return min(1.0, top_score / (mass + forfeited))

    def search(self, query: str, n: int) -> list[tuple[str, float]]:
        """Return top-n (chunk_id, score) pairs for a query.

        Returns nothing when no query term is rare enough to rank on:
        abstaining is strictly better than ordering the whole corpus by
        where the query's filler words happen to fall.
        """

        if self._index is None or not self._ids:
            return []
        tokens = self.discriminating_tokens(query)
        if not tokens:
            logger.debug("[BM25] No discriminating term in %r — abstaining", query)
            return []
        scores = self._index.get_scores(tokens)
        indexed = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)[:n]
        return [(self._ids[i], float(s)) for i, s in indexed if s > 0]

    @property
    def is_ready(self) -> bool:
        return self._index is not None and len(self._ids) > 0
