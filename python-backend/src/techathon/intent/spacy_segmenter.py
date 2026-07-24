"""spaCy-based clause segmentation.

Drop-in alternative to the regex-based `split_clauses()` that uses spaCy's
dependency parser to find coordinated structures (the linguistic feature
underlying "X and Y" / "X, Y, and Z" / "X or Y" multi-intent prompts).

Trade-off vs. the regex segmenter:
  + Handles Oxford-comma lists, ``or`` / ``but`` coordination, any verb (no whitelist)
  + Deterministic and offline after one model download
  - +~50 MB install (spacy + en_core_web_sm), +~50 ms init, +~5 ms per parse

Install once:
    python -m spacy download en_core_web_sm
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

from techathon.intent.segmenter import _STARTS_WITH_IMPERATIVE, merge_short_fragments

if TYPE_CHECKING:  # avoid forcing the heavy spacy import at module load
    import spacy.language

# Conjunctions / discourse markers that can leak into a slice when we split at
# conj-verb boundaries; strip them on either side after slicing.
_LEADING_CONJ = re.compile(
    r"^[\s,;.]*(?:and|or|but|then|also|plus|nor|so|yet)\s+",
    re.IGNORECASE,
)
_TRAILING_CONJ = re.compile(
    r"\s+(?:and|or|but|then|also|plus|nor|so|yet)[\s,;.]*$",
    re.IGNORECASE,
)
_LEADING_COORD = re.compile(r"^(?:and|or|then|also|plus)\s+", re.IGNORECASE)

DEFAULT_MODEL = "en_core_web_sm"


class SpacySegmenter:
    """Clause segmenter backed by a small spaCy NLP pipeline.

    The model is loaded lazily, so importing this module stays cheap (no startup
    penalty for users who construct a SpacySegmenter but never call ``.split()``).
    """

    def __init__(self, model_name: str = DEFAULT_MODEL, min_words: int = 3):
        self.model_name = model_name
        self.min_words = min_words
        self._nlp: "spacy.language.Language | None" = None

    @property
    def nlp(self) -> "spacy.language.Language":
        if self._nlp is None:
            import spacy  # heavy import, deferred

            try:
                # Load the full pipeline. We tried disabling ner/lemmatizer/attribute_ruler
                # for speed, but doing so produced different parse output on imperatives
                # (conj-verb dep labels went missing on prompts like "X and Y"). The
                # marginal speed win wasn't worth the correctness loss.
                self._nlp = spacy.load(self.model_name)
            except OSError as exc:
                raise RuntimeError(
                    f"spaCy model '{self.model_name}' is not installed.\n"
                    f"Run once:  python -m spacy download {self.model_name}"
                ) from exc
        return self._nlp

    def split(self, text: str) -> list[str]:
        """Split a prompt into clauses. Same contract as ``split_clauses()``."""
        text = text.strip()
        if not text:
            return []

        doc = self.nlp(text)
        clauses: list[str] = []
        for sent in doc.sents:
            clauses.extend(self._split_sentence(sent))

        # Use the shared merge helper so spaCy and regex segmenters behave identically:
        # too-short fragments merge back UNLESS they start with an imperative verb.
        return merge_short_fragments(clauses, self.min_words) or [text]

    @staticmethod
    def _split_sentence(sent) -> list[str]:
        # Find verbs CONJ-attached to another verb: these are parallel actions
        # joined by "and" / "or" / "then" / etc. — the structure that signals
        # multiple intents within a single sentence.
        conj_verbs = [
            tok for tok in sent
            if tok.dep_ == "conj" and tok.pos_ in {"VERB", "AUX"}
        ]
        if not conj_verbs:
            return [sent.text.strip()]

        # Slice the sentence at each conjunct verb's start position.
        boundaries = sorted({sent.start} | {v.i for v in conj_verbs} | {sent.end})

        pieces: list[str] = []
        for start, end in zip(boundaries[:-1], boundaries[1:]):
            span = sent.doc[start:end]
            piece = span.text.strip()
            piece = _LEADING_CONJ.sub("", piece)
            piece = _TRAILING_CONJ.sub("", piece)
            piece = piece.strip(" ,;.")
            if piece:
                pieces.extend(SpacySegmenter._split_on_comma_imperatives(piece))
        return pieces

    @staticmethod
    def _split_on_comma_imperatives(text: str) -> list[str]:
        """Split on commas when the following chunk starts with an imperative verb.

        spaCy can occasionally tag imperative verbs as nouns in list-like prompts
        (e.g. "find ..., search ..., and summarize ..."), which hides a real clause
        boundary from dependency-based splitting. This fallback keeps behavior aligned
        with the regex segmenter for action lists while avoiding noun-list splits.
        """
        if "," not in text:
            return [text]

        chunks = [c.strip() for c in text.split(",")]
        if len(chunks) < 2:
            return [text]

        pieces: list[str] = [chunks[0]]
        for chunk in chunks[1:]:
            candidate = _LEADING_COORD.sub("", chunk.strip())
            if candidate and _STARTS_WITH_IMPERATIVE.match(candidate):
                pieces.append(candidate)
            elif pieces:
                pieces[-1] = f"{pieces[-1]}, {chunk.strip()}".strip()
            else:
                pieces.append(chunk.strip())

        return [p.strip(" ,;.") for p in pieces if p.strip(" ,;.")]
