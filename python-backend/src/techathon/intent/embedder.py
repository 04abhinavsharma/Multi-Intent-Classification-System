"""Embedding model wrapper + per-domain example loader.

Uses sentence-transformers locally. The model is lazy-loaded on first use so that
modules importing this file (e.g., the segmenter tests) don't pay startup cost.

Scoring strategy: for each query clause we compute cosine similarity against
**every** canonical example, then take the maximum per domain. Compared to
averaging into a single centroid, this:
  - handles multi-modal domains (one domain spanning several phrasings) better,
  - gives us the *best-matching example* for free, which feeds Intent.matched_example
    for demo-time explainability.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, TYPE_CHECKING

import numpy as np
import yaml

from techathon.schemas import Domain

if TYPE_CHECKING:  # avoid hard import at module load
    from sentence_transformers import SentenceTransformer


DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_EXAMPLES_PATH = Path(__file__).parent / "domain_examples.yaml"


class DomainEmbedder:
    """Loads canonical examples per domain and embeds them once at startup."""

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        examples_path: str | Path | None = None,
    ):
        self.model_name = model_name
        self.examples_path = Path(examples_path) if examples_path else DEFAULT_EXAMPLES_PATH
        self._model: "SentenceTransformer | None" = None
        self._domain_examples: dict[Domain, list[str]] | None = None
        self._domain_example_embeddings: dict[Domain, np.ndarray] | None = None

    @property
    def model(self) -> "SentenceTransformer":
        if self._model is None:
            from sentence_transformers import SentenceTransformer  # heavy import, deferred
            self._model = SentenceTransformer(self.model_name)
        return self._model

    @property
    def domain_examples(self) -> dict[Domain, list[str]]:
        if self._domain_examples is None:
            self._domain_examples = self._load_examples()
        return self._domain_examples

    @property
    def domain_example_embeddings(self) -> dict[Domain, np.ndarray]:
        if self._domain_example_embeddings is None:
            self._domain_example_embeddings = self._embed_all_examples()
        return self._domain_example_embeddings

    def _load_examples(self) -> dict[Domain, list[str]]:
        with open(self.examples_path, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}

        result: dict[Domain, list[str]] = {}
        for domain_str, examples in raw.items():
            if not examples:
                continue
            try:
                domain = Domain(domain_str)
            except ValueError as exc:
                raise ValueError(
                    f"Unknown domain '{domain_str}' in {self.examples_path}. "
                    f"Valid: {[d.value for d in Domain]}"
                ) from exc
            result[domain] = list(examples)
        return result

    def _embed_all_examples(self) -> dict[Domain, np.ndarray]:
        result: dict[Domain, np.ndarray] = {}
        for domain, examples in self.domain_examples.items():
            embeddings = self.model.encode(examples, normalize_embeddings=True)
            result[domain] = np.asarray(embeddings)
        return result

    def embed(self, texts: Iterable[str]) -> np.ndarray:
        """Returns L2-normalized embeddings, shape (N, D)."""
        return np.asarray(self.model.encode(list(texts), normalize_embeddings=True))

    def score_against_domains(
        self, texts: list[str]
    ) -> list[dict[Domain, tuple[float, str]]]:
        """For each text, return ``{domain: (max_cosine, best_example_text)}``.

        Cosine is raw (in [-1, 1] in theory, typically [0, 1] for English text).
        The classifier applies softmax on top of these raw cosines.
        """
        if not texts:
            return []
        vectors = self.embed(texts)
        examples_by_domain = self.domain_examples
        embeddings_by_domain = self.domain_example_embeddings

        results: list[dict[Domain, tuple[float, str]]] = []
        for vec in vectors:
            domain_results: dict[Domain, tuple[float, str]] = {}
            for domain, example_embs in embeddings_by_domain.items():
                # All vectors are normalized -> dot product == cosine similarity.
                similarities = example_embs @ vec   # shape (E,)
                best_idx = int(np.argmax(similarities))
                domain_results[domain] = (
                    float(similarities[best_idx]),
                    examples_by_domain[domain][best_idx],
                )
            results.append(domain_results)
        return results
