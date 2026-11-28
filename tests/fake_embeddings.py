"""Deterministic fake embedding backend for tests.

Maps synonym groups onto shared vector dimensions so "sea" and "ocean"
embed close together while sharing no keyword — enough to exercise the
semantic retrieval path without downloading a model.
"""

import re


class FakeBackend:
    """Bag-of-concepts embeddings with a synonym table."""

    CONCEPTS = (
        frozenset({"sea", "ocean", "marine", "waves", "tide", "saltwater"}),
        frozenset({"espresso", "coffee", "brew", "caffeine"}),
        frozenset({"budget", "finance", "money", "savings"}),
        frozenset({"bike", "bicycle", "chain", "cycling"}),
    )

    def __init__(
        self,
        available: bool = True,
        model_id: str = "fake:v1",
        max_input_tokens: int = 6000,
    ) -> None:
        self.available = available
        self._model_id = model_id
        self._max_input_tokens = max_input_tokens
        # One entry per embed_texts() call, holding the texts it received.
        self.calls: list[list[str]] = []

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def max_input_tokens(self) -> int:
        return self._max_input_tokens

    def is_available(self) -> bool:
        return self.available

    def query_text(self, text):
        # Symmetric, like the fastembed models it stands in for.
        return text

    def embed_texts(self, texts):
        if not self.available:
            raise RuntimeError("fake backend is unavailable")
        texts = list(texts)
        self.calls.append(texts)
        return [self._vector(text) for text in texts]

    def _vector(self, text: str) -> list[float]:
        tokens = set(re.findall(r"\w+", text.lower()))
        vector = [float(len(tokens & group)) for group in self.CONCEPTS]
        # Constant tail dimension keeps every vector non-zero so cosine
        # distance is always defined.
        vector.append(0.1)
        return vector

    @property
    def embedded_texts(self) -> list[str]:
        """All texts ever embedded, flattened in call order."""

        return [text for call in self.calls for text in call]
